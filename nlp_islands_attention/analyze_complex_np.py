#!/usr/bin/env python3
"""Original-only SLOR analysis for BLiMP complex NP island minimal pairs.

Place alongside analyze.py and slor.py from the adjunct-island project.
Example: python analyze_complex_np.py --input data/complex_NP_island.jsonl \
    --device cuda --local-files-only
"""
import argparse
import gc
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from slor import MODELS, Unigram, CausalScorer
from analyze import atomic_csv, make_items, mean_ci, paired_stats, holm, sha256

ROOT = Path(__file__).resolve().parent
LABELS = ('good', 'bad')


def load_pairs(path):
    """Accept BLiMP JSONL (or a JSON array), without changing any sentences."""
    raw = Path(path).read_text(encoding='utf-8-sig')
    if raw.lstrip().startswith('['):
        rows = json.loads(raw)
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError('Expected at least two BLiMP sentence pairs')
    seen = set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or 'pairID' not in row or row['pairID'] is None:
            raise ValueError(f'Entry {i}: missing pairID')
        pair_id = str(row['pairID'])
        if not pair_id.strip() or pair_id in seen:
            raise ValueError(f'Entry {i}: empty or duplicate pairID {pair_id!r}')
        seen.add(pair_id)
        for label in LABELS:
            s = row.get('sentence_' + label)
            if not isinstance(s, str) or not s.strip():
                raise ValueError(f'Pair {pair_id}: invalid sentence_{label}')
    return rows


def find_input():
    candidates = [ROOT / folder / name for folder in ('data', '.')
                  for name in ('complex_NP_island.jsonl', 'complex_np_island.jsonl',
                               'complex_NP_island.json', 'complex_np_island.json')]
    found = [p for p in candidates if p.is_file()]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError('Multiple complex NP datasets found; specify --input PATH')
    raise FileNotFoundError('Complex NP dataset not found; specify --input PATH')


def score_dataset(args, rows, out):
    if args.unigram_counts:
        saved = json.loads(Path(args.unigram_counts).read_text(encoding='utf-8'))
        if args.alpha is not None and args.alpha != saved['alpha']:
            raise ValueError('--alpha conflicts with the saved unigram counts')
        unigram = Unigram(saved['counts'], saved['alpha'])
        corpus = str(args.unigram_counts)
    else:
        unigram = Unigram.from_corpus(args.unigram_corpus, 1.0 if args.alpha is None else args.alpha)
        corpus = str(args.unigram_corpus or 'NLTK Brown')
    items = make_items({'original': rows}, unigram)
    counts_path = out / 'unigram_counts.json'
    counts_path.write_text(json.dumps({'alpha': unigram.alpha, 'counts': dict(unigram.counts)},
                                      sort_keys=True) + '\n', encoding='utf-8')
    settings = dict(input_sha256=sha256(args.input), unigram_counts_sha256=sha256(counts_path),
                    corpus=corpus, alpha=unigram.alpha, n_pairs=len(rows), dtype=args.dtype,
                    bos='model BOS or EOS fallback', score_eos=False,
                    punctuation_in_lm=True, punctuation_in_unigram=False,
                    versions={p: importlib.metadata.version(p) for p in
                              ['torch', 'transformers', 'numpy', 'scipy', 'pandas', 'nltk']},
                    python=platform.python_version(), dataset='complex_NP_island')
    unique = list(dict.fromkeys(item['sentence'] for item in items))
    for name in args.models:
        print(f'Scoring {name}: {len(items)} sentences', flush=True)
        scorer = CausalScorer(name, args.device, args.dtype, args.local_files_only, args.revision)
        # Materialize generator first; compatible with Python < 3.10.
        values = list(scorer.score(unique, args.batch_size))
        if len(values) != len(unique):
            raise ValueError(f'{name}: expected {len(unique)} scores, got {len(values)}')
        scores = dict(zip(unique, values))
        records = []
        for item in items:
            logp, tokens = scores[item['sentence']]
            records.append({**item, 'model': name, 'model_id': scorer.model_id,
                            'model_revision': scorer.revision, 'lm_logprob': logp,
                            'lm_token_count': tokens,
                            'slor': (logp - item['unigram_logprob']) / item['word_count']})
        if not np.isfinite([r['slor'] for r in records]).all():
            raise ValueError(f'Nonfinite scores for {name}')
        atomic_csv(pd.DataFrame(records), out / f'scores_{name}.csv')
        (out / f'metadata_{name}.json').write_text(json.dumps({**settings,
            'model_id': scorer.model_id, 'model_revision': scorer.revision,
            'device': str(scorer.device), 'batch_size': args.batch_size}, indent=2) + '\n', encoding='utf-8')
        del scorer
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'Completed {name}', flush=True)


def summarize(scores, models, pair_ids):
    if scores.duplicated(['model', 'condition', 'pairID', 'label']).any():
        raise ValueError('Duplicate score keys')
    if not np.isfinite(scores['slor']).all():
        raise ValueError('Nonfinite SLORs')
    if set(scores.model) != set(models) or set(scores.condition) != {'original'}:
        raise ValueError('Unexpected models or conditions')
    means, tests = [], []
    for name in models:
        wide = scores[scores.model == name].pivot(index='pairID', columns='label', values='slor')
        if set(wide.columns) != set(LABELS) or wide.isna().any().any() or set(wide.index) != pair_ids:
            raise ValueError(f'Incomplete or unexpected pairs for {name}')
        for label in LABELS:
            mean, sd, sem, lo, hi = mean_ci(wide[label])
            means.append(dict(model=name, condition='original', label=label, n=len(wide),
                              mean_slor=mean, sd=sd, sem=sem, ci95_low=lo, ci95_high=hi))
        tests.append(dict(model=name, condition='original', **paired_stats(wide['good'] - wide['bad'])))
    tests = pd.DataFrame(tests)
    tests['p_holm'] = holm(tests['p_raw'])
    tests['significant_holm_0.05'] = tests['p_holm'] < .05
    return pd.DataFrame(means), tests


def plot_results(means, tests, models, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, (label, color) in enumerate(zip(LABELS, ('#377eb8', '#e17c36'))):
        d = means[means.label == label].set_index('model').loc[models]
        ax.bar(x + (j-.5)*.36, d.mean_slor, width=.36,
               yerr=d.ci95_high-d.mean_slor, capsize=4, label=label.capitalize(), color=color)
    ax.axhline(0, color='0.4', linewidth=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel('Mean SLOR (natural log / word)')
    ax.set_title('BLiMP complex NP island sentences')
    ax.legend(frameon=False)
    fig.text(.5, .015, 'Error bars: 95% t confidence intervals for each mean (not paired differences).',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'slor_original.{ext}', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    d = tests.set_index('model').loc[models]
    ax.errorbar(x, d.mean_difference, yerr=d.difference_ci95_high-d.mean_difference,
                fmt='o', capsize=4, color='#377eb8')
    ax.axhline(0, color='0.4', linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel('Mean paired SLOR difference (good − bad)')
    ax.set_title('Complex NP island preference')
    fig.text(.5, .015, 'Error bars: 95% unadjusted paired t confidence intervals.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'paired_differences.{ext}', dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, help='BLiMP JSONL or JSON array (default: locate complex_NP_island.jsonl)')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'complex_np_results')
    p.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    source = p.add_mutually_exclusive_group()
    source.add_argument('--unigram-corpus', help='External plain-text corpus; defaults to NLTK Brown')
    source.add_argument('--unigram-counts', help='Reuse unigram_counts.json from adjunct-island results')
    p.add_argument('--alpha', type=float, help='Unigram smoothing (default 1, or saved alpha)')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='auto')
    p.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    p.add_argument('--revision', default='main')
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--limit', type=int, help='First N pairs for a smoke test')
    args = p.parse_args()
    if len(set(args.models)) != len(args.models):
        p.error('Duplicate models')
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    if args.input is None:
        args.input = find_input()
    rows = load_pairs(args.input)
    if args.limit is not None:
        if not 2 <= args.limit <= len(rows):
            p.error('--limit must be between 2 and dataset size')
        rows = rows[:args.limit]
    out = args.output_dir
    # Avoid accidentally replacing existing adjunct-island output files.
    if (out / 'adjunct_island_fronted.json').exists() or (out / 'fronting_interaction_tests.csv').exists():
        p.error('Output directory contains adjunct-island results; choose a separate --output-dir')
    out.mkdir(parents=True, exist_ok=True)
    print(f'Loaded {len(rows)} pairs from {args.input}', flush=True)
    score_dataset(args, rows, out)
    scores = pd.concat([pd.read_csv(out / f'scores_{name}.csv', dtype={'pairID': str},
                                    keep_default_na=False) for name in args.models], ignore_index=True)
    means, tests = summarize(scores, args.models, {str(r['pairID']) for r in rows})
    for name, table in [('sentence_scores', scores), ('summary_means', means), ('paired_tests', tests)]:
        atomic_csv(table, out / f'{name}.csv')
    plot_results(means, tests, args.models, out)
    print(tests[['model', 'n_pairs', 'mean_difference', 'p_raw', 'p_holm']].to_string(index=False))
    print(f'Wrote tables and figures to {out}', flush=True)


if __name__ == '__main__':
    main()
