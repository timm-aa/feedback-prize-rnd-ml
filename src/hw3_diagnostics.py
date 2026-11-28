"""Controlled input changes and span-level diagnostic helpers for HW3."""
import hashlib
import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from .data import CLASSES


def typo_text(essay_id, text, rate, seed):
    if not 0 <= rate <= 1:
        raise ValueError("Typo rate must be in [0, 1]")
    digest = hashlib.sha256(f"{seed}:{essay_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    result = list(text)
    eligible = changed = total = 0
    for token in re.finditer(r"\S+", text):
        total += 1
        runs = list(re.finditer(r"[A-Za-z]+", token.group()))
        if not runs:
            continue
        run = max(runs, key=lambda x: x.end() - x.start())
        word = run.group()
        offsets = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]] if len(word) >= 5 else []
        if not offsets:
            continue
        eligible += 1
        # Consume both draws for every eligible token, independently of rate.
        selected = rng.random()
        offset = offsets[int(rng.integers(len(offsets)))]
        if selected < rate:
            index = token.start() + run.start() + offset
            result[index], result[index + 1] = result[index + 1], result[index]
            changed += 1
    return "".join(result), {"eligible_words": eligible, "changed_words": changed, "total_words": total}


def nested_group_ids(train_docs, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("Train fraction must be in (0, 1]")
    groups = np.array(sorted(train_docs.group.unique()))
    order = np.random.default_rng(seed).permutation(len(groups))
    keep = set(groups[order[:max(1, math.ceil(fraction * len(groups)))]] )
    return set(train_docs.loc[train_docs.group.isin(keep), "id"])


def f1_vector(counts):
    tp, fp, fn = counts.T
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros(len(CLASSES)), where=denominator > 0)


def bootstrap(counts_by_condition, groups, iterations, seed):
    unique, inverse = np.unique(groups, return_inverse=True)
    clustered = {}
    for name, counts in counts_by_condition.items():
        aggregate = np.zeros((len(unique), len(CLASSES), 3), dtype=np.int64)
        np.add.at(aggregate, inverse, counts)
        clustered[name] = aggregate
    rng = np.random.default_rng(seed)
    samples = {name: np.empty((iterations, len(CLASSES))) for name in clustered}
    for b in range(iterations):
        indices = rng.integers(0, len(unique), len(unique))
        for name, counts in clustered.items():
            samples[name][b] = f1_vector(counts[indices].sum(axis=0))
    return samples


def span_error_inventory(gold, predictions):
    """Reproduce the existing greedy one-to-one matcher and retain FN/FP context."""
    g, p = defaultdict(list), defaultdict(list)
    for row in gold[["id", "discourse_type", "predictionstring"]].itertuples(index=False, name=None):
        g[str(row[0])].append({"class": row[1], "words": set(map(int, row[2].split()))})
    for row in predictions[["id", "class", "predictionstring"]].itertuples(index=False, name=None):
        p[str(row[0])].append({"class": row[1], "words": set(map(int, row[2].split()))})
    inventory = []
    totals = np.zeros((7, 3), dtype=np.int64)
    for essay_id in sorted(set(g) | set(p)):
        truth, pred = g[essay_id], p[essay_id]
        overlaps = {}
        edges = []
        for i, a in enumerate(truth):
            for j, b in enumerate(pred):
                inter = len(a["words"] & b["words"])
                if inter:
                    oa, ob = inter / len(a["words"]), inter / len(b["words"])
                    overlaps[i, j] = (inter, oa, ob)
                    if a["class"] == b["class"] and oa >= .5 and ob >= .5:
                        edges.append((-max(oa, ob), -min(oa, ob), i, j))
        used_g, used_p = set(), set()
        for _, _, i, j in sorted(edges):
            if i not in used_g and j not in used_p:
                used_g.add(i)
                used_p.add(j)
        for ci, label in enumerate(CLASSES):
            tp = sum(truth[i]["class"] == label for i in used_g)
            totals[ci] += tp, sum(b["class"] == label for b in pred) - tp, sum(a["class"] == label for a in truth) - tp
        inventory.append({"id": essay_id, "gold": truth, "pred": pred,
                          "unmatched_gold": [i for i in range(len(truth)) if i not in used_g],
                          "unmatched_pred": [j for j in range(len(pred)) if j not in used_p],
                          "overlaps": overlaps})
    return inventory, totals


def select_error_cases(inventory):
    pools = defaultdict(list)
    for doc in inventory:
        truth, pred, overlap = doc["gold"], doc["pred"], doc["overlaps"]
        for i in doc["unmatched_gold"]:
            a = truth[i]
            candidates = [(v[0], j, v) for (gi, j), v in overlap.items() if gi == i]
            wrong = [(inter, j, v) for inter, j, v in candidates if pred[j]["class"] != a["class"] and min(v[1:]) >= .5]
            same = [(inter, j, v) for inter, j, v in candidates if pred[j]["class"] == a["class"]]
            if wrong:
                _, j, _ = max(wrong)
                kind = "rare_role" if a["class"] == "Rebuttal" else "wrong_class"
                pools[kind].append((doc, i, [j]))
            if len(same) >= 2 and all(v[1] < .5 for _, _, v in same):
                pools["fragmentation"].append((doc, i, [j for _, j, _ in sorted(same, reverse=True)]))
            if same and len(same) == 1 and min(same[0][2][1:]) < .5:
                pools["boundary"].append((doc, i, [same[0][1]]))
        for j in doc["unmatched_pred"]:
            b = pred[j]
            same_gold = [(v[0], i, v) for (i, pj), v in overlap.items() if pj == j and truth[i]["class"] == b["class"]]
            if len(same_gold) >= 2 and all(v[2] < .5 for _, _, v in same_gold):
                _, i, _ = max(same_gold)
                pools["overmerge"].append((doc, i, [j]))
    selected, used = {}, set()
    for kind in ["wrong_class", "rare_role", "fragmentation", "overmerge", "boundary"]:
        for doc, i, js in pools[kind]:
            key = (doc["id"], i)
            if key not in used:
                selected[kind] = (doc, i, js)
                used.add(key)
                break
    if len(selected) != 5:
        raise ValueError(f"Not enough distinct real error categories: {list(selected)}")
    return selected, {kind: len(pool) for kind, pool in pools.items()}
