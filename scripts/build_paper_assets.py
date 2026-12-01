#!/usr/bin/env python3
"""Generate LaTeX tables and vector figures from the official study outputs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    'bm25_standard': 'BM25', 'dense_standard': 'Dense LSA', 'hybrid_standard': 'Hybrid',
    'hybrid_confidence': 'Confidence only', 'hybrid_gate': 'Full gate',
    'gate_no_sufficiency': 'Without sufficiency', 'gate_no_version': 'Without currency',
    'gate_no_authority': 'Without precedence', 'gate_no_conflict': 'Without conflict check',
}
HYBRIDS = ('hybrid_standard', 'hybrid_confidence', 'hybrid_gate')
STATES = ('answerable', 'stale', 'insufficient', 'conflicting')
COLORS = ('#50698A', '#AE591D', '#176C5B')


def percentage(value):
    return f'{value * 100:.1f}'


def pct(value):
    return percentage(value) + r'\%'


def table(path, headers, rows, columns):
    lines = [r'\begin{tabular}{' + columns + '}', r'\toprule',
             ' & '.join(headers) + r' \\', r'\midrule']
    lines.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
    lines.extend((r'\bottomrule', r'\end{tabular}'))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_tables(output, results, cases):
    systems = results['systems']
    composition = Counter(row['stress_type'] for row in cases)
    table(output / 'composition.tex', ('Condition', 'Cases', 'Change to retrievable evidence'), (
        (label, composition[key], description) for key, label, description in (
            ('none', 'Clean', 'Current evidence available'),
            ('archived_only', 'Archived only', 'Withhold the current passage'),
            ('withheld', 'Missing', 'Withhold both calendar versions'),
            ('peer_contradiction', 'Peer conflict', 'Inject a conflicting passage with equal rank'),
            ('lower_authority_contradiction', 'Lower-authority disagreement', 'Inject a conflicting passage with lower rank'),
        )), '@{}lrl@{}')
    table(output / 'overall.tex', ('System', 'Case acc.', 'Coverage', 'Risk', 'Unsupported'), (
        (label, *(pct(systems[name]['overall'][metric]) for metric in
                  ('accuracy', 'coverage', 'selective_risk', 'unsupported_answer_rate')))
        for name, label in LABELS.items()), '@{}lrrrr@{}')
    table(output / 'splits.tex', ('System', 'Clean acc.', 'Stress acc.', 'Clean cov.', 'Stress cov.'), (
        (LABELS[name], *(pct(systems[name]['by_split'][split][metric]) for metric in ('accuracy', 'coverage')
                         for split in ('clean', 'stress'))) for name in HYBRIDS), '@{}lrrrr@{}')
    table(output / 'diagnostics.tex', ('System', 'Support', 'Current', 'Recall@5', 'Conflict recall'), (
        (LABELS[name], *(pct(systems[name]['overall'][metric]) for metric in
          ('citation_support_rate', 'current_version_selection_rate', 'retrieval_recall',
           'contradiction_detection_recall'))) for name in HYBRIDS), '@{}lrrrr@{}')
    table(output / 'matched.tex', ('Split', 'Answers', 'Coverage', 'Hybrid', 'Confidence', 'Gate'), (
        (key.title(), entry['answers'], pct(entry['coverage']), *(pct(entry['risk'][name]) for name in HYBRIDS))
        for key, entry in ((key, results['matched_coverage'][key]) for key in ('overall', 'clean', 'stress'))),
        '@{}lrrrrr@{}')
    pairs = results['paired_comparisons']
    table(output / 'paired.tex', ('Compared system', r'$\Delta$ case acc. (pp)', r'95\% interval (pp)'), (
        (LABELS[name], percentage(entry['mean_accuracy_difference']),
         ' to '.join(map(percentage, entry['ci_95'])))
        for name in LABELS if name != 'hybrid_gate'
        for entry in (pairs[f'hybrid_gate_minus_{name}'],)), '@{}lrr@{}')


def write_macros(output, results, cases):
    gate = results['systems']['hybrid_gate']['overall']
    matched = results['matched_coverage']['overall']
    run = results['run']
    software = run['software']
    values = {
        'CaseCount': gate['cases'], 'TopicCount': len({case['topic'] for case in cases}),
        'GateAcc': pct(gate['accuracy']), 'GateCoverage': pct(gate['coverage']), 'GateRisk': pct(gate['selective_risk']),
        'MatchedCoverage': pct(matched['coverage']), 'MatchedGateRisk': pct(matched['risk']['hybrid_gate']),
        'MatchedHybridRisk': pct(matched['risk']['hybrid_standard']),
        'MatchedConfRisk': pct(matched['risk']['hybrid_confidence']),
        'GateConflictRecall': pct(gate['contradiction_detection_recall']),
        'BootstrapSamples': f'{run["bootstrap_samples"]:,}', 'StudySeed': run['seed'],
        'PythonVersion': software['python'], 'NumPyVersion': software['numpy'],
        'SklearnVersion': software['scikit-learn'], 'YamlVersion': software['PyYAML'],
        'StudySeconds': f'{run["compute"]["elapsed_seconds"]:.2f}',
        'TopK': run['configs']['hybrid_gate']['top_k'],
        'ConfidenceThreshold': run['configs']['hybrid_confidence']['confidence_threshold'],
    }
    (output / 'values.tex').write_text(''.join(
        rf'\newcommand{{\{name}}}{{{value}}}' + '\n' for name, value in values.items()), encoding='utf-8')


def save(fig, output, name, png=False):
    fig.savefig(output / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    if png:
        fig.savefig(output / f'{name}.png', dpi=160)
    plt.close(fig)


def percent_axis(axis, which='y'):
    getattr(axis, f'{which}axis').set_major_formatter(PercentFormatter(1))


def plot_risk(output, results, curves):
    fig, ax = plt.subplots(figsize=(7, 3.25), layout='constrained')
    for name, color, style, marker in zip(HYBRIDS, COLORS, ('--', ':', '-'), ('s', '^', 'o'), strict=True):
        points = sorted({(float(row['coverage']), float(row['risk'])) for row in curves
                         if row['system'] == name and float(row['coverage']) > 0})
        ax.plot(*zip(*points, strict=True), linestyle=style, marker=marker, color=color,
                markerfacecolor='white', markersize=4, label=LABELS[name])
    ax.axvline(results['matched_coverage']['overall']['coverage'], color='#777777', linewidth=0.8, linestyle='-.')
    ax.set(xlabel='Questions answered', ylabel='Error among answers', xlim=(0, 1.03), ylim=(-0.015, 0.61))
    percent_axis(ax, 'x')
    percent_axis(ax)
    ax.legend(frameon=False, loc='upper left')
    ax.grid(axis='y', alpha=0.23)
    save(fig, output, 'risk-coverage', png=True)


def plot_splits(output, systems):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7, 3.1), layout='constrained')
    for ax, split in zip(axes, ('clean', 'stress'), strict=True):
        metrics = [systems[name]['by_split'][split] for name in HYBRIDS]
        x = range(len(metrics))
        ax.bar([a - 0.18 for a in x], [m['accuracy'] for m in metrics], 0.33, color='#176C5B', label='Case accuracy')
        ax.bar([a + 0.18 for a in x], [m['coverage'] for m in metrics], 0.33, color='#AAB9CB', label='Answer coverage')
        ax.set(title=f'{split.capitalize()} cases', xticks=x, xticklabels=[LABELS[name] for name in HYBRIDS], ylim=(0, 1.09))
        ax.grid(axis='y', alpha=0.2)
        percent_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='outside upper center', ncol=2)
    save(fig, output, 'clean-stress')


def plot_ablation(output, results):
    fig, ax = plt.subplots(figsize=(7, 2.35), layout='constrained')
    variants = [name for name in LABELS if name.startswith('gate_no_')]
    estimates = [results['paired_comparisons'][f'hybrid_gate_minus_{name}'] for name in variants]
    middle = [100 * entry['mean_accuracy_difference'] for entry in estimates]
    bounds = [[abs(center - 100 * entry['ci_95'][side]) for center, entry in zip(middle, estimates, strict=True)]
              for side in (0, 1)]
    ax.errorbar(middle, range(len(variants)), xerr=bounds, fmt='o', capsize=4, color='#176C5B')
    ax.set(yticks=range(len(variants)), yticklabels=[LABELS[name] for name in variants],
           xlabel='Accuracy gain of the full gate (percentage points)', xlim=(0, 68))
    ax.invert_yaxis()
    ax.axvline(0, color='#555555', linewidth=0.8)
    ax.grid(axis='x', alpha=0.24)
    save(fig, output, 'ablation-effects')


def plot_decisions(output, rows):
    gate = [item for item in rows if item['system'] == 'hybrid_gate']
    counts = Counter((item['evidence_state'], item['metadata']['gate_state']) for item in gate)
    matrix = [[counts[(expected, predicted)] for predicted in STATES] for expected in STATES]
    fig, ax = plt.subplots(figsize=(6.25, 3.6), layout='constrained')
    ax.imshow(matrix, cmap='GnBu', vmin=0, vmax=max(map(max, matrix)), aspect='auto')
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha='center', va='center', color='white' if count >= 80 else '#17212C')
    ax.set(xlabel='Gate decision', ylabel='Expected evidence state', xticks=range(4), yticks=range(4),
           xticklabels=STATES, yticklabels=STATES)
    save(fig, output, 'evidence-states')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/tamu')
    parser.add_argument('--benchmark', type=Path, default=ROOT / 'data/tamu/benchmark.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'paper/generated')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = json.loads((args.results / 'metrics.json').read_text(encoding='utf-8'))
    cases = [json.loads(line) for line in args.benchmark.read_text(encoding='utf-8').splitlines()]
    rows = [json.loads(line) for line in (args.results / 'evaluation_rows.jsonl').read_text(encoding='utf-8').splitlines()]
    with (args.results / 'risk_coverage.csv').open(encoding='utf-8') as source:
        curves = list(csv.DictReader(source))
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    write_tables(args.output, results, cases)
    write_macros(args.output, results, cases)
    plot_risk(args.output, results, curves)
    plot_splits(args.output, results['systems'])
    plot_ablation(args.output, results)
    plot_decisions(args.output, rows)


if __name__ == '__main__':
    main()
