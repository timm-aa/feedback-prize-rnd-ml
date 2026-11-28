"""Generate the HW3 research report from OOF diagnostics and robustness checks."""
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'feedback-prize-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .data import CLASSES, LABELS


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def table(headers, rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str, r))+' |' for r in rows)


def ci(value):
    return f'[{value[0]:.4f}; {value[1]:.4f}]'


def main():
    cfg = load('configs/hw3.json')
    root = Path(cfg['output_dir'])
    figs = root/'figures'
    figs.mkdir(exist_ok=True)
    metrics = load(root/'metrics.json')
    meta = load(root/'run_metadata.json')
    checks = load(root/'verification.json')
    slices = pd.read_csv(root/'slices.csv')
    classes = pd.read_csv(root/'class_slices.csv')
    folds = pd.read_csv(root/'fold_metrics.csv')
    noise = load(root/'noise_audit.json')
    cases = load(root/'error_cases.json')
    case_notes = load('docs/HW3_CASE_NOTES.json')
    # Refine explanations from the actual span sequence, independently of fitting.
    private_cases = load(root/'private/error_cases.json')
    by_case = {row['case']: row for row in private_cases}
    all_predictions = pd.read_csv(root/'predictions/train100_oof.csv')
    merge_classes = set(load('configs/hw2.json')['selective_merge_classes'])
    for case in cases:
        note = case_notes[case['case']]
        for key in ['gold_class', 'gold_start', 'gold_end_exclusive']:
            if note[key] != case[key]:
                raise ValueError('Case notes must refer to the selected original spans')
        case['content_summary'] = note['summary']
        source = by_case[case['case']]
        nearby = []
        for row in all_predictions.loc[all_predictions.id == source['id']].itertuples(index=False):
            words = list(map(int, row.predictionstring.split()))
            if min(words) < case['gold_end_exclusive'] and max(words) >= case['gold_start']:
                nearby.append({'class': getattr(row, '_1'), 'start': min(words), 'end_exclusive': max(words)+1})
        nearby.sort(key=lambda row: row['start'])
        case['overlapping_prediction_sequence'] = nearby
        if case['category'] == 'wrong_class':
            predicted = case['predictions'][0]['class']
            case['observed_pattern'] = f'Вместо gold {case["gold_class"]} предсказан {predicted}; оба overlap удовлетворяют порогу, но класс различается.'
            case['cause_hypothesis'] = 'Позиция автора в начале эссе может восприниматься как вступление: относительная позиция и вводная лексика не устанавливают риторическую функцию однозначно.' if case['gold_class'] == 'Position' and predicted == 'Lead' else 'Лексическое сходство и позиция фразы не определяют риторическую роль однозначно; ограниченного соседнего контекста может быть недостаточно.'
        elif case['category'] == 'fragmentation':
            interrupted = sorted({row['class'] for row in nearby if row['class'] != case['gold_class']})
            case['observed_pattern'] = 'Последовательность пересекающих gold предсказаний: '+', '.join(f'{r["class"]} [{r["start"]}, {r["end_exclusive"]})' for r in nearby)+'.'
            if case['gold_class'] in merge_classes:
                case['cause_hypothesis'] = f'Для {case["gold_class"]} объединение разрешено, но внутри одного gold-фрагмента предсказаны другие типы ({", ".join(interrupted) or "граница абзаца"}), что прерывает цепочку. Возможная причина — локальная классификация разнородных предложений одного аргумента. Это не следствие запрета объединять короткие роли.'
            else:
                case['cause_hypothesis'] = 'Для этого типа decoder сохраняет кандидатные границы; длинный gold-аргумент может распадаться на части, каждая из которых не достигает 50% покрытия.'
        elif case['category'] == 'rare_role':
            case['observed_pattern'] = 'Фрагмент ответа на возражение размечен Rebuttal, но пересекающийся prediction имеет другой тип; сигнал роли и последующее обоснование не выделены вместе.'
        elif case['category'] == 'overmerge':
            case['observed_pattern'] = f'Один несопоставленный prediction пересекает {case["same_class_gold_spans_overlapped"]} отдельных gold-фрагмента того же класса; coverage prediction остаётся ниже 50%.'
        else:
            case['observed_pattern'] = 'Класс совпадает, но один из двух overlap ниже 50%; эта пара не проходит правило matching.'
        source.update({key: case[key] for key in ['cause_hypothesis', 'observed_pattern', 'overlapping_prediction_sequence', 'content_summary']})
    (root/'error_cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    (root/'private/error_cases.json').write_text(json.dumps(private_cases, ensure_ascii=False, indent=2), encoding='utf-8')
    original = '# Пять реальных OOF-ошибок выбранной модели ДЗ2\n\n'
    for row in private_cases:
        original += f'## {row["case"]}. {row["title"]}\n\nID `{row["id"]}`, fold {row["fold"]}. Gold {row["gold_class"]}, [{row["gold_start"]}, {row["gold_end_exclusive"]}).\n\n> {row["gold_text"]}\n\nКонтекст:\n\n> {row["context"]}\n\nНаблюдение: {row["observed_pattern"]}\n\nПредсказания: `{json.dumps(row["predictions"], ensure_ascii=False)}`.\n\nГипотеза причины: {row["cause_hypothesis"]}\n\n'
    (root/'private/error_examples.md').write_text(original, encoding='utf-8')
    baseline = metrics['train100']
    conditions = ['train100', 'train50', 'train20', 'typo05', 'typo10']
    robustness = []
    for name in conditions:
        m = metrics[name]
        group = folds.loc[folds.condition == name]
        row = {'condition': name, 'train_essays_min': int(group.train_essays.min()),
               'train_essays_max': int(group.train_essays.max()),
               'validation_essays_total': int(group.validation_essays.sum()),
               'fold_mean': m['fold_mean'], 'fold_std': m['fold_std'], 'oof_macro_f1': m['macro_f1'],
               'oof_micro_f1': m['micro_f1'], 'ci95_low': m['bootstrap_ci95'][0],
               'ci95_high': m['bootstrap_ci95'][1], 'delta_from_clean': m['delta_from_clean'],
               'paired_delta_ci95_low': m['paired_delta_ci95'][0],
               'paired_delta_ci95_high': m['paired_delta_ci95'][1]}
        for f in range(3):
            row[f'fold_{f}'] = m['fold_values'][f]
        robustness.append(row)
    pd.DataFrame(robustness).to_csv(root/'robustness.csv', index=False)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    specifications = [('length_group', 'Essay length in whitespace-separated words'),
                      ('boundary_group', 'Longest automatic candidate in essay')]
    labels = {'short_lt250': '<250', 'medium_250_499': '250–499', 'long_500_799': '500–799',
              'tail_ge800': '≥800', 'has_candidate_ge80': '≥80 words', 'all_candidates_lt80': '<80 words'}
    for ax, (axis, title) in zip(axes, specifications):
        part = slices.loc[slices.axis == axis]
        x = np.arange(len(part))
        ax.bar(x, part.macro_f1, color='#315b75')
        ax.errorbar(x, part.macro_f1, yerr=np.vstack([part.macro_f1-part.ci95_low, part.ci95_high-part.macro_f1]),
                    fmt='none', color='#1b2730', capsize=5)
        ax.set(xticks=x, xticklabels=[labels[g] for g in part.group], xlabel=title,
               ylabel='OOF span macro F1 (0–1)', title=title)
        for i, row in enumerate(part.itertuples()):
            ax.text(i, .015, f'n={row.essays:,}', ha='center', fontsize=9, color='white')
    fig.suptitle('Frozen HW2 model · observational slices · 95% cluster-bootstrap CI')
    fig.savefig(figs/'slices.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    x = np.arange(len(classes))
    axes[0].barh(classes['class'], classes.gold_spans, color='#315b75')
    axes[0].set(xlabel='Number of gold discourse spans', ylabel='Discourse type', title='Class support in OOF validation')
    axes[0].invert_yaxis()
    axes[1].barh(classes['class'], classes.f1, color='#315b75')
    axes[1].errorbar(classes.f1, x, xerr=np.vstack([classes.f1-classes.ci95_low, classes.ci95_high-classes.f1]),
                     fmt='none', color='#1b2730', capsize=4)
    axes[1].set(xlabel='OOF span F1 (0–1)', ylabel='Discourse type', title='Class F1 with 95% cluster-bootstrap CI')
    axes[1].invert_yaxis()
    fig.suptitle('Source: reports/hw3/class_slices.csv · all 15,594 OOF essays')
    fig.savefig(figs/'class_quality.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, names, xs, xlabel, title in [
        (axes[0], ['train20', 'train50', 'train100'], [.2, .5, 1], 'Share of original train essay groups', 'Train-size sensitivity'),
        (axes[1], ['train100', 'typo05', 'typo10'], [0, .05, .1], 'Requested typo fraction among eligible words', 'Input typo sensitivity')]:
        ys = [metrics[n]['macro_f1'] for n in names]
        ax.plot(xs, ys, marker='o', color='#315b75', label='Pooled OOF macro F1')
        ax.errorbar(xs, ys, yerr=np.array([[metrics[n]['macro_f1']-metrics[n]['bootstrap_ci95'][0],
                                          metrics[n]['bootstrap_ci95'][1]-metrics[n]['macro_f1']] for n in names]).T,
                    fmt='none', capsize=5, color='#1b2730')
        ax.set(xlabel=xlabel, ylabel='Span macro F1 (0–1)', title=title, xticks=xs)
        ax.legend(fontsize=8)
    fig.suptitle('One changed factor at a time · same 3 validation folds · 95% cluster-bootstrap CI')
    fig.savefig(figs/'robustness.png', dpi=150)
    plt.close(fig)
    matrix = pd.read_csv(root/'candidate_confusion.csv', index_col=0).to_numpy()
    normalized = matrix/np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    im = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f'{normalized[i,j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if normalized[i,j] > .55 else 'black')
    ax.set(xticks=range(8), xticklabels=LABELS, yticks=range(8), yticklabels=LABELS,
           xlabel='Predicted candidate class', ylabel='Gold majority candidate class',
           title='Frozen HW2 model · OOF candidate confusion\nRow-normalized diagnostic; boundary errors require span matching')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    fig.colorbar(im, ax=ax, label='Fraction within true candidate class (0–1)')
    fig.savefig(figs/'confusion.png', dpi=150)
    plt.close(fig)

    text = '# ДЗ3. Feedback Prize: ошибки, устойчивость и ограничения\n\n'
    text += f'Выбрана конфигурация **context_decoder** из ДЗ2: контекстный TF-IDF + позиционные признаки + balanced SGD logistic loss + selective decoder. Основной результат воспроизведён: **{baseline["fold_mean"]:.4f} ± {baseline["fold_std"]:.4f}** по трём фолдам; pooled OOF macro span F1 **{baseline["macro_f1"]:.4f}**, 95% CI **{ci(baseline["bootstrap_ci95"])}**.\n\n'
    text += 'Эксперимент ДЗ2: [таблица](reports/hw2/experiments.csv), [конфигурация](configs/hw2.json), [отчёт](HW2.md). План ДЗ3 до просмотра новых метрик: [HW3_PLAN.md](docs/HW3_PLAN.md). Новая модель не выбирается, гиперпараметры не подбираются.\n\n'
    text += '## 1. Данные, метрика и протокол\n\n'
    text += '15 594 английских ученических эссе, 144 293 gold-фрагмента, семь риторических типов. Анализируется вся размеченная выборка через OOF: каждое эссе предсказано только моделью, обученной на других эссе. Разбиение — прежний 3-fold StratifiedGroupKFold, seed=42; одинаковые нормализованные тексты входят в одну группу. Исходные тексты и разметка не исправляются.\n\n'
    text += 'Основная метрика неизменна: macro span F1. Для одного эссе и класса gold и prediction сопоставляются однозначно при пересечении не менее 50% от длины **каждого** фрагмента. Несопоставленные predictions — FP, gold — FN; F1=2TP/(2TP+FP+FN), затем среднее семи классов. Дополнительно показываются micro F1 и поклассовые precision/recall/F1. Индексы соответствуют исходному `.split()`.\n\n'
    text += 'Исходные кандидаты, context_weight=0,35, structure_weight=0,5, alpha=1e-5, max_iter=60, tol=1e-3, seed модели=42, словарь до 40 000 уни-/биграмм, min_df=3 и список объединяемых классов полностью перенесены из ДЗ2. Все преобразования и веса классов обучаются только на соответствующем train. Новые улучшения и абляции не выполнялись.\n\n'
    text += '## 2. Пять типовых ошибок\n\n'
    text += 'Ниже — детерминированно выбранные реальные OOF-ошибки, установленные тем же span-matching, что используется для основной метрики. Нумерация слов начинается с нуля, интервалы полуоткрытые [start, end). Пулы категорий могут пересекаться; их численности нельзя складывать. Для читаемости добавлены краткие пересказы из [заметок к кейсам](docs/HW3_CASE_NOTES.json): это не цитаты и не тексты, на которых запускалась модель. Числа и границы относятся к оригиналам. Локальные цитаты и контекст находятся в `reports/hw3/private/error_examples.md` и восстанавливаются запуском.\n\n'
    for case in cases:
        text += f'### {case["case"]}. {case["title"]}\n\n'
        text += '**Содержание примера (пересказ):** '+case['content_summary']+'\n\n'
        status = 'не сопоставлен (FN)' if case['is_unmatched_gold'] else 'может быть сопоставлен с другим prediction'
        text += f'**Наблюдение:** gold `{case["gold_class"]}` [{case["gold_start"]}, {case["gold_end_exclusive"]}), {case["gold_words"]} слов; {status}. Число обнаруженных случаев этой категории в OOF: {case["eligible_cases_in_oof"]}.\n\n'
        text += case['observed_pattern']+'\n\n'
        text += table(['Predicted class', 'Границы', 'Слов', 'Пересечение', 'Overlap gold', 'Overlap prediction', 'Prediction FP'],
                      [[p['class'], f'[{p["start"]}, {p["end_exclusive"]})', p['words'], p['intersection_words'],
                        f'{p["overlap_gold"]:.3f}', f'{p["overlap_prediction"]:.3f}', 'да' if p['is_unmatched_prediction'] else 'нет'] for p in case['predictions']])
        text += f'\n\nДля показанных predictions число пересекающихся gold-фрагментов того же типа, что выбранный gold: {case["same_class_gold_spans_overlapped"]}.\n\n'
        text += f'**Гипотеза причины:** {case["cause_hypothesis"]}\n\n'
        implication = {'wrong_class': 'При верных границах неверная роль всё равно даёт ошибку; лексического сходства недостаточно.',
                       'rare_role': 'Высокая общая метрика не гарантирует полезной обратной связи по ответам на возражения.',
                       'fragmentation': 'Целостность аргумента зависит и от правильных локальных классов, и от правил границ; даже объединяемая роль может быть раздроблена.',
                       'overmerge': 'Одинаковый тип соседних частей не доказывает, что это один аргумент.',
                       'boundary': 'Даже правильный класс нельзя считать корректным извлечением без достаточного overlap.'}
        text += f'**Вывод для применения:** {implication[case["category"]]}\n\n'
    text += 'Разметка тоже может быть неоднозначной: аудит ДЗ1 обнаружил 1258 повторных word-назначений, из них 993 с разными типами. Это наблюдение о границах, а не доказательство ошибочности каждого gold. Пять выбранных случаев не переразмечивались вручную; объяснения поведения модели остаются гипотезами.\n\n'
    text += '## 3. Диагностика по срезам\n\n'
    for axis, title in [('length_group', 'Длина эссе'), ('boundary_group', 'Длинные участки без кандидатной границы')]:
        text += f'### {title}\n\n'
        part = slices.loc[slices.axis == axis]
        text += table(['Группа', 'Эссе', 'Групп дубликатов', 'Gold spans', 'OOF macro F1', '95% CI', 'Micro F1'],
                      [[r.group, r.essays, r.normalized_groups, r.gold_spans, f'{r.macro_f1:.4f}',
                        ci([r.ci95_low,r.ci95_high]), f'{r.micro_f1:.4f}'] for r in part.itertuples()])
        low, high = part.loc[part.macro_f1.idxmin()], part.loc[part.macro_f1.idxmax()]
        text += f'\n\n**Наблюдение:** минимальный F1 — `{low["group"]}` ({low.macro_f1:.4f}, {low.essays} эссе), максимальный — `{high["group"]}` ({high.macro_f1:.4f}, {high.essays} эссе). Разница точечных оценок {high.macro_f1-low.macro_f1:.4f}; её причинность или значимость по перекрытию отдельных CI не устанавливается.\n\n'
        if axis == 'length_group':
            text += '**Гипотеза:** длина связана с числом аргументов и их классовым составом, а короткому эссе может недоставать контекстных маркеров. Группа >=800 проверяет хвост распределения; её интервал следует учитывать вместе с меньшим размером. **Вывод:** средний F1 не заменяет оценку на длинах, характерных для реального использования.\n\n'
        else:
            text += 'Порог >=80 слов фиксирован в плане. Это proxy трудной сегментации, а не установленная ошибка пунктуации: грамматически корректное длинное предложение тоже попадает в группу. **Гипотеза:** один кандидат может перекрывать несколько риторических элементов. **Вывод:** длинные участки требуют отдельной проверки границ; наблюдательные группы не доказывают, что проблема вызвана только пунктуацией.\n\n'
    text += '![Метрики по срезам](reports/hw3/figures/slices.png)\n\nКаждая строка таблицы содержит те же OOF-предсказания выбранной модели; интервалы строятся отдельно внутри когорты.\n\n'
    text += '### Типы аргументов и редкие классы\n\n'
    text += table(['Тип', 'Эссе с gold', 'Gold spans', 'Pred spans', 'Precision', 'Recall', 'F1', '95% CI F1'],
                  [[r._asdict()['class'] if 'class' in r._asdict() else classes.iloc[i]['class'], r.essays_with_gold,
                    r.gold_spans, r.predicted_spans, f'{r.precision:.4f}', f'{r.recall:.4f}', f'{r.f1:.4f}', ci([r.ci95_low,r.ci95_high])]
                   for i,r in enumerate(classes.itertuples(index=False))])
    worst = classes.loc[classes.f1.idxmin()]
    best = classes.loc[classes.f1.idxmax()]
    text += f'\n\n**Наблюдение:** минимальный F1 у {worst["class"]}: {worst.f1:.4f}, precision={worst.precision:.4f}, recall={worst.recall:.4f}; gold-поддержка {int(worst.gold_spans)} фрагментов в {int(worst.essays_with_gold)} эссе. Максимальный F1 у {best["class"]}: {best.f1:.4f}. Это одновременно показывает слабую и более устойчивую стороны решения.\n\n'
    text += '**Гипотеза:** редкие ответы на возражение требуют отношений между аргументами, которые локальные n-граммы и соседний контекст моделируют ограниченно. Малое число gold-положительных усиливает неопределённость; оценка должна учитывать интервалы, а не только ранжировать классы. **Вывод:** автоматическое замечание о наличии или отсутствии редкой роли требует проверки преподавателем.\n\n![Поддержка и F1](reports/hw3/figures/class_quality.png)\n\n![Confusion matrix](reports/hw3/figures/confusion.png)\n\nМатрица нормирована по истинной кандидатной метке и включает O. Это вспомогательная классификационная диагностика: она не учитывает ошибок границ и не заменяет span F1.\n\n'
    text += '## 4. Две проверки устойчивости\n\n'
    text += 'Обе проверки относятся к данным и условиям обучения, а не к отключению компонентов. Во всех условиях модельная конфигурация одна, результаты не используются для выбора новой лучшей модели. Ни один validation-текст не переносится в train.\n\n'
    for title, names in [('Сокращение обучающей выборки', ['train100','train50','train20']),
                         ('Опечатки только в validation', ['train100','typo05','typo10'])]:
        text += f'### {title}\n\n'
        text += table(['Условие', 'Train эссе на фолд', 'Val эссе суммарно', 'Macro F1 mean ± std', 'OOF macro F1', '95% CI', 'Δ к чистому train100', 'Парный CI Δ'],
                      [[n, f'{int(folds.loc[folds.condition==n,"train_essays"].min())}–{int(folds.loc[folds.condition==n,"train_essays"].max())}',
                        int(folds.loc[folds.condition==n,'validation_essays'].sum()),
                        f'{metrics[n]["fold_mean"]:.4f} ± {metrics[n]["fold_std"]:.4f}', f'{metrics[n]["macro_f1"]:.4f}',
                        ci(metrics[n]['bootstrap_ci95']), f'{metrics[n]["delta_from_clean"]:+.4f}', ci(metrics[n]['paired_delta_ci95'])] for n in names])
        if names[1] == 'train50':
            text += '\n\nМеняется только число train-групп: вложенные префиксы одной случайной перестановки, subset_seed=2026+fold. Группы дубликатов не дробятся, все восемь train-классов проверены. Validation и seed модели=42 фиксированы. TF-IDF/IDF/class weights переобучаются только на выбранной доле train; alpha, decoder, веса контекста и число эпох не подбираются. Фактические размеры и словарь каждого запуска: [fold_metrics.csv](reports/hw3/fold_metrics.csv).\n\n'
        else:
            text += '\n\nМодели обучены на чистом train100 и не переобучаются между уровнями шума. В выбранных whitespace-словах переставляются две разные соседние внутренние ASCII-буквы (последовательность букв >=5); пробелы, пунктуация, первые/последние буквы последовательности, длины и word-индексы сохраняются. Кандидаты построены заново и проверены на идентичные границы. Seed опечаток=1001, детерминированный поток по essay id. При 5% множество затронутых слов вложено в 10%.\n\n'
            text += table(['Условие', 'Подходящих слов', 'Изменено', '% подходящих', '% всех слов'],
                          [[n, noise[n]['eligible_words'], noise[n]['changed_words'],
                            f'{100*noise[n]["changed_words"]/noise[n]["eligible_words"]:.2f}',
                            f'{100*noise[n]["changed_words"]/noise[n]["total_words"]:.2f}'] for n in ['typo05','typo10']])
            text += '\n\n5%/10% относятся к подходящим словам, а не ко всем словам корпуса. Это контролируемый синтетический stress test; OCR/ASR-ошибки, удаление пунктуации и смена тем этим тестом не проверены.\n\n'
        for name in names[1:]:
            d = metrics[name]
            lower, upper = d['paired_delta_ci95']
            verdict = 'снижение подтверждается условным парным CI' if upper < 0 else ('рост подтверждается условным парным CI' if lower > 0 else 'CI включает ноль: эффект неразличим этим ресемплингом')
            text += f'- **{name}:** Δ={d["delta_from_clean"]:+.4f}; {verdict}.\n'
        text += '\n'
    text += '![Проверки устойчивости](reports/hw3/figures/robustness.png)\n\nЛинии — pooled OOF F1; интервалы — cluster-bootstrap. В таблицах отдельно приведён выборочный std между фолдами. Эти две меры неопределённости не взаимозаменяемы. Перекрытие отдельных CI на графике не проверяет разность условий: для неё используется парный CI в таблице.\n\n'
    text += 'Дополнительный срез реакции отдельных ролей (поклассовый span F1):\n\n'
    text += table(['Тип', 'Чистый train100', 'Train50', 'Train20', 'Опечатки 5%', 'Опечатки 10%'],
                  [[label, *[f'{metrics[n]["per_class"][label]["f1"]:.4f}' for n in conditions]]
                   for label in ['Claim', 'Rebuttal', 'Evidence']])
    text += '\n\nОбщий macro F1 может скрывать различную реакцию ролей. Эта таблица описательна; выводы об устойчивости конкретного класса требуют учитывать его поддержку и дополнительную неопределённость.\n\n'
    text += '## 5. Ограничения и риски применения\n\n'
    text += '- **Область применимости:** английские ученические эссе сходного жанра и риторическая разметка семи типов. Модель не оценивает истинность аргумента, качество знаний или оценку за работу. Перенос на другие языки, темы, возрастные группы и жанры отдельно не проверен.\n'
    text += f'- **Редкие роли:** Rebuttal F1={metrics["train100"]["per_class"]["Rebuttal"]["f1"]:.4f}; значительная часть положительных пропускается, а часть найденных ложная. Автоматическая рекомендация «добавить ответ на возражение» может быть неверной. Нужна проверка человеком.\n'
    text += '- **Границы:** пять разобранных типов показывают, что ошибки возникают не только в классе. Кандидатная сегментация и ручной decoder могут и дробить, и склеивать аргументы; идеальная candidate accuracy не означала бы идеального извлечения.\n'
    text += '- **Качество ввода:** тест опечаток показывает только конкретный измеренный сценарий. Даже малая чувствительность к перестановке букв не гарантирует устойчивости к отсутствию знаков препинания, OCR, перефразированию или adversarial-примерам.\n'
    text += '- **Объём данных:** уменьшение train оценивается при одном наборе вложенных подвыборок. Разница включает изменение содержания train и обученного словаря; повторные subset seeds не проверены. Реальный сбор данных может иметь другую кривую качества.\n'
    text += '- **Шум/неоднозначность разметки:** риторические роли могут допускать несколько трактовок, встречаются пересечения word-границ. Нельзя автоматически считать каждое расхождение ошибкой модели или каждую спорную gold-метку неверной.\n'
    text += '- **Практические риски:** ложные замечания могут вводить ученика и преподавателя в заблуждение. Модель пригодна только как исследовательский помощник с проверкой человеком; доказательств пригодности для автоматического выставления оценок нет. Демографических атрибутов нет, поэтому fairness между такими группами не оценена.\n'
    text += '- **Утечки и контроль:** целые эссе и нормализованные дубликаты не пересекают train/val; все обучаемые преобразования и class weights — train-only. Контекст использует только слова того же эссе. Истинные границы на inference не подаются. Test/leaderboard не используются. Неизвестные авторские связи, prompts и near-duplicates полностью не контролируются.\n'
    text += '- **Границы статистических выводов:** те же фолды уже использовались в ДЗ1–2 для анализа и выбора конфигурации; это диагностика известной validation, а не независимая итоговая оценка. Bootstrap ресемплирует группы фиксированных OOF-предсказаний и не учитывает повторное обучение, другие seed и selection bias. Нужен отдельный закрытый test для выводов о переносе. Наблюдательные срезы не устанавливают причинность.\n\n'
    text += '## 6. Выводы по результатам\n\n'
    text += f'1. Контроль совпал с ДЗ2: macro F1={baseline["macro_f1"]:.4f}. Поэтому новые различия не объясняются сменой baseline или основной метрики.\n'
    text += f'2. Сильнее всего предсказывается {best["class"]} (F1={best.f1:.4f}), слабее — {worst["class"]} (F1={worst.f1:.4f}). Использовать одну среднюю оценку для всех риторических ролей нельзя.\n'
    for number, (axis, title) in enumerate([('length_group','Длина'), ('boundary_group','Кандидатные границы')], 3):
        part = slices.loc[slices.axis==axis]
        text += f'{number}. {title}: диапазон групповых macro F1 {part.macro_f1.min():.4f}–{part.macro_f1.max():.4f}. Размеры и интервалы групп существенны; причинный эффект фактора не установлен.\n'
    text += f'5. Опечатки 10% подходящих слов изменили F1 на {metrics["typo10"]["delta_from_clean"]:+.4f}; train20 — на {metrics["train20"]["delta_from_clean"]:+.4f}. Это результаты двух фиксированных сценариев чувствительности, а не новые условия выбора модели.\n'
    text += '6. Перед практическим применением нужны независимая оценка на целевой аудитории, проверка редких ролей и границ и человеческий контроль. Новые улучшения на основе этих наблюдений относятся к будущей работе и здесь не тестируются.\n\n'
    text += '## 7. Воспроизведение и артефакты\n\nPython 3.9–3.12, CPU, зависимости проекта из `requirements.txt`. Папка `feedback-prize-2021/` в корне.\n\n```bash\npython3 -m venv .venv\nsource .venv/bin/activate\npython -m pip install -r requirements.txt\nbash scripts/run_hw3.sh\n```\n\nОтдельные этапы:\n\n```bash\npython3 -m unittest discover -s tests -v\npython3 -m src.hw3_analyze --config configs/hw3.json\npython3 -m src.hw3_report\npython3 scripts/package_hw3.py\n```\n\n'
    text += 'ДЗ2 целиком переобучать не требуется: конфигурация, selected_model.json и агрегированные метрики используются как reference, а три полных fold-контроля пересоздаются в ДЗ3. Если сохранён split ДЗ2, он сверяется напрямую; иначе детерминированно воспроизводится тем же кодом и версиями. Словари для уменьшенного train обучаются заново.\n\n'
    text += f'Всего {checks["fit_count"]} fit-запусков и {checks["validation_evaluations"]} оценок; время {meta["elapsed_seconds"]:.1f} с. Модели fold train100 и OOF-predictions каждого условия сохраняются локально, исходные файлы ДЗ1–2 не перезаписываются. Пять оригинальных ошибок с текстами сохраняются в игнорируемой private-папке. Проверки не обращаются к test.\n\n'
    text += '- [slices.csv](reports/hw3/slices.csv), [class_slices.csv](reports/hw3/class_slices.csv): размеры, метрики и интервалы по группам.\n- [robustness.csv](reports/hw3/robustness.csv), [metrics.json](reports/hw3/metrics.json): пять условий, фолды и парные интервалы.\n- [fold_metrics.csv](reports/hw3/fold_metrics.csv), [events.jsonl](reports/hw3/events.jsonl), [noise_audit.json](reports/hw3/noise_audit.json): конфигурации условий, фактические размеры и шум.\n- [error_cases.json](reports/hw3/error_cases.json), [error_categories.json](reports/hw3/error_categories.json): реальные числовые карточки и частоты диагностических категорий.\n- [run_metadata.json](reports/hw3/run_metadata.json), [verification.json](reports/hw3/verification.json): hashes, версии, сверка с ДЗ2 и проверки протокола.\n\n'
    text += '## 8. Источники и происхождение\n\n[Условия ДЗ3](https://github.com/PikaChuChuMF/RnD-ML-Course-2026-2/blob/main/HW_3/HomeWork_3.md), [метрика Feedback Prize](https://www.kaggle.com/competitions/feedback-prize-2021/overview/evaluation), код и артефакты ДЗ2. В ДЗ3 реализованы контролируемые опечатки, вложенные train-подвыборки, диагностика span-ошибок, срезы, интервалы и отчёт с помощью Codex. Чужие notebooks, внешние данные и pretrained-веса не использованы.\n'
    Path('HW3.md').write_text(text, encoding='utf-8')
    print('Created HW3.md, robustness.csv and four diagnostic figures')


if __name__ == '__main__':
    main()
