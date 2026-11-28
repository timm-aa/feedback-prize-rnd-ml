"""Diagnose the frozen HW2 model: OOF slices, input noise and train reduction."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .data import CLASSES, LABELS, candidates, load_training
from .hw2_model import ContextBaseline, decode_selective
from .hw3_diagnostics import (typo_text, nested_group_ids, bootstrap,
                              span_error_inventory, select_error_cases)
from .metrics import score_spans, metrics_from_counts
from .train import make_folds, save_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/hw3.json')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    model_cfg = json.loads(Path(cfg['hw2_config']).read_text())
    selected = json.loads(Path(cfg['hw2_selected']).read_text())
    if selected['name'] != cfg['selected_experiment'] or not selected['context'] or not selected['selective_merge']:
        raise ValueError('HW3 requires the actually selected context_decoder configuration from HW2')
    started = time.perf_counter()
    root, artifact = Path(cfg['output_dir']), Path(cfg['artifacts_dir'])
    for folder in [root, root/'private', root/'splits', root/'predictions', artifact]:
        folder.mkdir(parents=True, exist_ok=True)
    print('Auditing raw data and reproducing HW2 OOF validation...', flush=True)
    gold, frame, docs, _, audit = load_training(model_cfg['data_dir'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        docs = make_folds(docs, model_cfg)
    split_warnings = [str(w.message) for w in caught]
    split_match = None
    previous = Path('reports/hw2/splits/essay_folds.csv')
    if previous.exists():
        pd.testing.assert_frame_equal(docs.set_index('id').sort_index(),
                                      pd.read_csv(previous).set_index('id').sort_index())
        split_match = True
    frame['fold'] = frame.id.map(docs.set_index('id').fold)
    docs.to_csv(root/'splits/essay_folds.csv', index=False)
    max_candidate = (frame.end-frame.start).groupby(frame.id).max()
    docs['max_candidate_words'] = docs.id.map(max_candidate)
    docs['length_group'] = pd.cut(docs.words, bins=[0, *cfg['length_cutoffs'], np.inf],
                                 labels=['short_lt250', 'medium_250_499', 'long_500_799', 'tail_ge800'], right=False)
    docs['boundary_group'] = np.where(docs.max_candidate_words >= cfg['long_candidate_threshold'],
                                      'has_candidate_ge80', 'all_candidates_lt80')
    save_json(root/'config_resolved.json', {'analysis': cfg, 'frozen_model': model_cfg, 'selected': selected})
    save_json(root/'data_audit.json', audit)
    metadata = {'started_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
                'platform': platform.platform(), 'scikit_learn': sklearn.__version__,
                'numpy': np.__version__, 'pandas': pd.__version__,
                'split_sha256': sha(root/'splits/essay_folds.csv'), 'same_split_as_hw2': split_match,
                'split_warnings': split_warnings, 'train_csv_sha256': audit['train_csv_sha256'],
                'text_manifest_sha256': audit['text_manifest_sha256'],
                'frozen_hw2_config_sha256': sha(cfg['hw2_config']),
                'plan_sha256': sha('docs/HW3_PLAN.md'),
                'source_sha256': {str(p): sha(p) for p in sorted(Path('src').glob('*.py'))},
                'model_selection': 'none; configuration frozen from HW2'}
    save_json(root/'run_metadata.json', metadata)
    (root/'events.jsonl').write_text('')
    predictions = {name: [] for name in ['train100', 'train50', 'train20', 'typo05', 'typo10']}
    fold_rows, noise_totals = [], {'typo05': {}, 'typo10': {}}
    clean_labels = np.full(len(frame), 'O', dtype=object)
    raw = {essay_id: (Path(model_cfg['data_dir'])/'train'/f'{essay_id}.txt').read_text(encoding='utf-8') for essay_id in docs.id}
    for fold in range(model_cfg['n_splits']):
        train_docs, val_docs = docs.loc[docs.fold != fold], docs.loc[docs.fold == fold]
        val_ids = set(val_docs.id)
        val = frame.loc[frame.fold == fold]
        val_gold = gold.loc[gold.id.isin(val_ids)]
        assert not set(train_docs.group) & set(val_docs.group)
        previous_subset = set(train_docs.id)
        for fraction in cfg['train_fractions']:
            condition = f'train{int(100*fraction)}'
            subset_ids = nested_group_ids(train_docs, fraction, cfg['subset_seed'] + fold)
            if not subset_ids <= previous_subset or subset_ids & val_ids:
                raise ValueError('Training subsets must be nested and exclude validation essays')
            previous_subset = subset_ids
            train = frame.loc[frame.id.isin(subset_ids)]
            if set(train.target) != set(LABELS):
                raise ValueError('Reduced train is missing a target class')
            t = time.perf_counter()
            with warnings.catch_warnings(record=True) as fit_warnings:
                warnings.simplefilter('always')
                with threadpool_limits(limits=2):
                    model = ContextBaseline(model_cfg).fit(train)
                    pred = model.predict(val)
            fit_predict_seconds = time.perf_counter()-t
            spans = decode_selective(val, pred, model_cfg['selective_merge_classes'])
            predictions[condition].append(spans)
            metrics, _, _ = score_spans(val_gold, spans, val_ids)
            row = {'condition': condition, 'check': 'train_size', 'fold': fold,
                   'model_seed': model_cfg['seed'], 'subset_seed': cfg['subset_seed']+fold,
                   'train_fraction_requested': fraction, 'train_essays': len(subset_ids),
                   'train_groups': train_docs.loc[train_docs.id.isin(subset_ids), 'group'].nunique(),
                   'train_candidates': len(train), 'validation_essays': len(val_ids),
                   'vocabulary_size': len(model.tfidf.vocabulary_),
                   'epochs': int(model.classifier.n_iter_), 'span_macro_f1': metrics['macro_f1'],
                   'span_micro_f1': metrics['micro_f1'], 'fit_predict_seconds': fit_predict_seconds,
                   'warnings': [str(w.message) for w in fit_warnings],
                   'logged_utc': datetime.now(timezone.utc).isoformat()}
            fold_rows.append(row)
            if fraction == 1:
                clean_labels[val.index] = pred
                joblib.dump(model, artifact/f'fold{fold}_train100.joblib', compress=3)
                for rate in cfg['typo_rates']:
                    name = f'typo{int(100*rate):02d}'
                    noisy_rows, totals = [], {'eligible_words': 0, 'changed_words': 0, 'total_words': 0}
                    for essay_id in sorted(val_ids):
                        text, stats = typo_text(essay_id, raw[essay_id], rate, cfg['typo_seed'])
                        for key in totals:
                            totals[key] += stats[key]
                        noisy_rows.extend(candidates(essay_id, text))
                    noisy = pd.DataFrame(noisy_rows)
                    columns = ['id', 'start', 'end', 'paragraph', 'doc_words']
                    pd.testing.assert_frame_equal(noisy[columns], val[columns].reset_index(drop=True))
                    t = time.perf_counter()
                    noisy_pred = model.predict(noisy)
                    spans = decode_selective(noisy, noisy_pred, model_cfg['selective_merge_classes'])
                    predictions[name].append(spans)
                    metrics, _, _ = score_spans(val_gold, spans, val_ids)
                    noise_row = {'condition': name, 'check': 'input_typos', 'fold': fold,
                                 'model_seed': model_cfg['seed'], 'typo_seed': cfg['typo_seed'],
                                 'train_essays': len(subset_ids), 'validation_essays': len(val_ids),
                                 'typo_rate_requested': rate, **totals,
                                 'span_macro_f1': metrics['macro_f1'], 'span_micro_f1': metrics['micro_f1'],
                                 'predict_score_seconds': time.perf_counter()-t,
                                 'candidate_boundaries_unchanged': True,
                                 'logged_utc': datetime.now(timezone.utc).isoformat()}
                    fold_rows.append(noise_row)
                    for key, value in totals.items():
                        noise_totals[name][key] = noise_totals[name].get(key, 0)+value
                    print(f'{name} fold={fold}: macro F1={metrics["macro_f1"]:.5f}', flush=True)
            print(f'{condition} fold={fold}: macro F1={row["span_macro_f1"]:.5f}; train={len(subset_ids)} essays, {fit_predict_seconds:.1f}s', flush=True)
            pd.DataFrame(fold_rows).to_csv(root/'fold_metrics.csv', index=False)
            (root/'events.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in fold_rows))
            del model
    sorted_ids = sorted(docs.id)
    counts_by_condition, results = {}, {}
    for name, pieces in predictions.items():
        spans = pd.concat(pieces, ignore_index=True).sort_values(['id', 'predictionstring']).reset_index(drop=True)
        spans.to_csv(root/'predictions'/f'{name}_oof.csv', index=False)
        metrics, counts, ids = score_spans(gold, spans, sorted_ids)
        np.save(artifact/f'{name}_counts.npy', counts)
        assert ids == sorted_ids
        values = [row['span_macro_f1'] for row in fold_rows if row['condition'] == name]
        metrics.update({'fold_values': values, 'fold_mean': float(np.mean(values)),
                        'fold_std': float(np.std(values, ddof=1)), 'prediction_spans': len(spans)})
        results[name], counts_by_condition[name] = metrics, counts
    reference = json.loads(Path(cfg['hw2_metrics']).read_text())[cfg['selected_experiment']]
    if abs(results['train100']['macro_f1']-reference['macro_f1']) > 1e-12:
        raise ValueError('Frozen full-train control did not reproduce HW2; do not interpret diagnostics')
    for label in CLASSES:
        assert results['train100']['per_class'][label] == reference['per_class'][label]
    print('Reproduced HW2 exactly. Computing paired cluster-bootstrap intervals...', flush=True)
    groups = docs.set_index('id').loc[sorted_ids, 'group'].to_numpy()
    samples = bootstrap(counts_by_condition, groups, cfg['bootstrap_iterations'], cfg['bootstrap_seed'])
    for name in results:
        score_samples = samples[name].mean(axis=1)
        results[name]['bootstrap_ci95'] = np.quantile(score_samples, [.025, .975]).tolist()
        for c, label in enumerate(CLASSES):
            results[name]['per_class'][label]['bootstrap_ci95'] = np.quantile(samples[name][:, c], [.025, .975]).tolist()
        diff = score_samples-samples['train100'].mean(axis=1)
        results[name]['delta_from_clean'] = results[name]['macro_f1']-results['train100']['macro_f1']
        results[name]['paired_delta_ci95'] = np.quantile(diff, [.025, .975]).tolist()
    save_json(root/'metrics.json', results)
    save_json(root/'noise_audit.json', noise_totals)
    positions = pd.Series(np.arange(len(sorted_ids)), index=sorted_ids)
    slice_rows = []
    base_counts = counts_by_condition['train100']
    for axis in ['length_group', 'boundary_group']:
        for value, cohort in docs.groupby(axis, observed=True, sort=True):
            indices = positions.loc[cohort.id].to_numpy()
            counts = base_counts[indices]
            point = metrics_from_counts(counts.sum(axis=0))
            boot = bootstrap({'slice': counts}, cohort.group.to_numpy(), cfg['bootstrap_iterations'], cfg['bootstrap_seed'])['slice'].mean(axis=1)
            ci = np.quantile(boot, [.025, .975])
            slice_rows.append({'axis': axis, 'group': str(value), 'essays': len(cohort),
                               'normalized_groups': cohort.group.nunique(), 'gold_spans': int(cohort.n_spans.sum()),
                               'macro_f1': point['macro_f1'], 'micro_f1': point['micro_f1'],
                               'ci95_low': float(ci[0]), 'ci95_high': float(ci[1])})
    pd.DataFrame(slice_rows).to_csv(root/'slices.csv', index=False)
    class_rows = []
    for label, m in results['train100']['per_class'].items():
        class_rows.append({'class': label, 'gold_spans': m['tp']+m['fn'],
                           'essays_with_gold': gold.loc[gold.discourse_type == label, 'id'].nunique(),
                           'predicted_spans': m['tp']+m['fp'], **{k: m[k] for k in ['precision', 'recall', 'f1', 'tp', 'fp', 'fn']},
                           'ci95_low': m['bootstrap_ci95'][0], 'ci95_high': m['bootstrap_ci95'][1]})
    pd.DataFrame(class_rows).to_csv(root/'class_slices.csv', index=False)
    pd.DataFrame(confusion_matrix(frame.target, clean_labels, labels=LABELS), index=LABELS,
                 columns=LABELS).to_csv(root/'candidate_confusion.csv')
    clean_spans = pd.read_csv(root/'predictions/train100_oof.csv')
    inventory, totals = span_error_inventory(gold, clean_spans)
    np.testing.assert_array_equal(totals, base_counts.sum(axis=0))
    selected_cases, frequencies = select_error_cases(inventory)
    public_cases, private_cases = [], []
    explanations = {
        'wrong_class': ('Неверный риторический тип', 'Локальные фактические формулировки не определяют роль аргумента; соседний TF-IDF-контекст может быть недостаточен для различения тезиса и обоснования.'),
        'rare_role': ('Пропущенный Rebuttal из-за другого типа', 'Ответ на возражение использует лексику несогласия и обоснования. Редкая роль и отсутствие явного моделирования связи с предыдущим аргументом могут приводить к путанице.'),
        'fragmentation': ('Дробление одного аргумента', 'Selective decoder сохраняет границы кандидатов у коротких ролей; один длинный gold-аргумент может распасться на несколько слишком коротких predictions.'),
        'overmerge': ('Избыточное объединение', 'Для длинных ролей decoder объединяет соседние одинаковые типы внутри абзаца и может склеить несколько самостоятельных gold-фрагментов.'),
        'boundary': ('Недостаточное перекрытие границ', 'Эвристические границы по пунктуации и абзацам могут не совпадать с границами риторического элемента. Правильного типа недостаточно для зачёта span.' )}
    for number, (kind, (doc, i, js)) in enumerate(selected_cases.items(), 1):
        a = doc['gold'][i]
        same_gold = [g for g in doc['gold'] if g['class'] == a['class'] and any(g['words'] & doc['pred'][j]['words'] for j in js)]
        prediction_records = []
        for j in js[:5]:
            b = doc['pred'][j]
            inter, og, op = doc['overlaps'][i, j]
            prediction_records.append({'class': b['class'], 'start': min(b['words']), 'end_exclusive': max(b['words'])+1,
                                       'words': len(b['words']), 'intersection_words': inter,
                                       'overlap_gold': og, 'overlap_prediction': op,
                                       'is_unmatched_prediction': j in doc['unmatched_pred']})
        card = {'case': f'case_{number:02d}', 'category': kind, 'title': explanations[kind][0],
                'gold_class': a['class'], 'gold_start': min(a['words']), 'gold_end_exclusive': max(a['words'])+1,
                'gold_words': len(a['words']), 'is_unmatched_gold': i in doc['unmatched_gold'],
                'predictions': prediction_records,
                'same_class_gold_spans_overlapped': len(same_gold),
                'eligible_cases_in_oof': frequencies[kind], 'cause_hypothesis': explanations[kind][1]}
        public_cases.append(card)
        words = raw[doc['id']].split()
        lo = max(0, min(a['words'])-15)
        hi = min(len(words), max(a['words'])+16)
        private_cases.append({**card, 'id': doc['id'], 'fold': int(docs.set_index('id').loc[doc['id'], 'fold']),
                              'gold_text': ' '.join(words[min(a['words']):max(a['words'])+1]),
                              'context_start': lo, 'context': ' '.join(words[lo:hi])})
    save_json(root/'error_cases.json', public_cases)
    save_json(root/'error_categories.json', frequencies)
    save_json(root/'private/error_cases.json', private_cases)
    private = '# Пять реальных OOF-ошибок выбранной модели ДЗ2\n\n'
    for case in private_cases:
        private += f'## {case["case"]}. {case["title"]}\n\nID `{case["id"]}`, fold {case["fold"]}; gold {case["gold_class"]}, слова [{case["gold_start"]}, {case["gold_end_exclusive"]}).\n\n> {case["gold_text"]}\n\nКонтекст с позиции {case["context_start"]}:\n\n> {case["context"]}\n\nПредсказания: `{json.dumps(case["predictions"], ensure_ascii=False)}`.\n\nГипотеза причины: {case["cause_hypothesis"]}\n\n'
    (root/'private/error_examples.md').write_text(private, encoding='utf-8')
    verification = {'hw2_control_reproduced_exactly': True, 'hw2_oof_macro_f1': reference['macro_f1'],
                    'same_split_as_hw2': split_match, 'all_15594_essays_evaluated_oof': len(sorted_ids) == 15594,
                    'group_disjoint': True, 'nested_group_subsets': True, 'all_train_classes_present': True,
                    'noise_preserves_word_indices_and_candidates': True,
                    'diagnostic_matching_equals_primary_metric': True, 'real_error_categories': len(public_cases),
                    'fit_count': 9, 'validation_evaluations': len(fold_rows),
                    'test_or_leaderboard_used': False}
    save_json(root/'verification.json', verification)
    metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
    metadata['elapsed_seconds'] = time.perf_counter()-started
    save_json(root/'run_metadata.json', metadata)
    print(json.dumps({name: m['fold_mean'] for name, m in results.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
