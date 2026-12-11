"""Score original/fronted BLiMP pairs, or aggregate existing model scores."""
import argparse
import gc
import json
import math
import platform
from pathlib import Path
import hashlib
import importlib.metadata

import numpy as np
import pandas as pd
from scipy import stats
from slor import MODELS, Unigram, CausalScorer, words
from transform import read_jsonl, transform_file

CONDITIONS = ['original', 'fronted']
LABELS = ['good', 'bad']


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()


def make_items(datasets, unigram):
    items = []
    for condition, rows in datasets.items():
        for row in rows:
            for label in LABELS:
                sentence = row['sentence_'+label]
                logp, length, oov = unigram.logprob(sentence)
                items.append(dict(condition=condition, pairID=str(row['pairID']), label=label,
                                  sentence=sentence, unigram_logprob=logp, word_count=length, oov_count=oov))
    return items


def atomic_csv(df, path):
    temp = path.with_suffix('.tmp')
    df.to_csv(temp, index=False)
    temp.replace(path)


def run_scores(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    original = read_jsonl(args.input)
    if args.limit is not None and not 2 <= args.limit <= len(original):
        raise ValueError('--limit must be between 2 and dataset size')
    fronted_path = out / 'adjunct_island_fronted.json'
    fronted = transform_file(args.input, fronted_path)
    if args.limit:
        original, fronted = original[:args.limit], fronted[:args.limit]
    unigram = Unigram.from_corpus(args.unigram_corpus, args.alpha)
    items = make_items({'original': original, 'fronted': fronted}, unigram)
    # All four forms of every pair have identical normalized word multisets.
    # Use this to assert our baseline is identical within each pair/condition.
    for a, b in zip(original, fronted):
        signatures = [sorted(words(row['sentence_'+label])) for row in (a,b) for label in LABELS]
        if not all(s == signatures[0] for s in signatures):
            raise ValueError(f"Word multiset changed in pair {a['pairID']}")
    counts_path = out / 'unigram_counts.json'
    counts_path.write_text(json.dumps({'alpha': unigram.alpha, 'counts': dict(unigram.counts)}, sort_keys=True)+'\n', encoding='utf-8')
    settings = dict(input_sha256=sha256(args.input), unigram_counts_sha256=sha256(counts_path),
                    corpus=str(args.unigram_corpus or 'NLTK Brown'), alpha=args.alpha,
                    n_pairs=len(original), dtype=args.dtype, bos='model BOS or EOS fallback',
                    score_eos=False, punctuation_in_lm=True, punctuation_in_unigram=False,
                    versions={p: importlib.metadata.version(p) for p in ['torch','transformers','numpy','scipy','pandas','nltk']},
                    python=platform.python_version())
    for name in args.models:
        print(f'Scoring {name}: {len(items)} sentences', flush=True)
        scorer = CausalScorer(name, args.device, args.dtype, args.local_files_only, args.revision)
        # Avoid repeated scoring if a string occurs more than once.
        unique = list(dict.fromkeys(item['sentence'] for item in items))
        score_values = list(scorer.score(unique, args.batch_size))
        assert len(unique) == len(score_values)
        scores = dict(zip(unique, score_values))
        records = []
        for item in items:
            logp, tokens = scores[item['sentence']]
            records.append({**item, 'model': name, 'model_id': scorer.model_id,
                            'model_revision': scorer.revision, 'lm_logprob': logp, 'lm_token_count': tokens,
                            'slor': (logp-item['unigram_logprob']) / item['word_count']})
        if not np.isfinite([r['slor'] for r in records]).all():
            raise ValueError(f'Nonfinite scores for {name}')
        atomic_csv(pd.DataFrame(records), out / f'scores_{name}.csv')
        (out / f'metadata_{name}.json').write_text(json.dumps({**settings, 'model_id': scorer.model_id,
            'model_revision': scorer.revision, 'device': str(scorer.device), 'batch_size': args.batch_size}, indent=2)+'\n')
        print(f'Completed {name}', flush=True)
        del scorer
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    sem = sd / math.sqrt(len(x))
    half = float(stats.t.ppf(.975, len(x)-1) * sem)
    return mean, sd, sem, mean-half, mean+half


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite p-values')
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p)-np.arange(len(p)))))
    return adjusted


def paired_stats(diff):
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    mean, sd, sem, lo, hi = mean_ci(diff)
    if sd == 0:
        # Explicit limiting cases, instead of NaN for identical differences.
        t, p, dz = (0., 1., 0.) if mean == 0 else (math.copysign(math.inf, mean), 0., math.copysign(math.inf, mean))
    else:
        t = mean/sem
        p = float(2*stats.t.sf(abs(t), n-1))
        dz = mean/sd
    return dict(n_pairs=n, mean_difference=mean, difference_sd=sd, difference_sem=sem,
                difference_ci95_low=lo, difference_ci95_high=hi, t_statistic=t, df=n-1,
                p_raw=p, cohens_dz=dz, fraction_positive=float(np.mean(diff>0)), fraction_tied=float(np.mean(diff==0)))


def summarize(scores):
    means, tests, interactions = [], [], []
    if scores.duplicated(['model','condition','pairID','label']).any():
        raise ValueError('Duplicate score keys')
    if not np.isfinite(scores['slor']).all():
        raise ValueError('Nonfinite SLORs')
    reference_ids = None
    for name in MODELS:
        sub = scores[scores.model == name]
        if sub.empty:
            continue
        wide = sub.pivot(index='pairID', columns=['condition','label'], values='slor')
        expected = {(c,l) for c in CONDITIONS for l in LABELS}
        if set(wide.columns) != expected or wide.isna().any().any() or len(wide)<2:
            raise ValueError(f'Incomplete pairs for {name}')
        if reference_ids is None:
            reference_ids = set(wide.index)
        elif set(wide.index) != reference_ids:
            raise ValueError('Different pairIDs across models')
        gaps = {}
        for condition in CONDITIONS:
            for label in LABELS:
                mean, sd, sem, lo, hi = mean_ci(wide[condition,label])
                means.append(dict(model=name, condition=condition, label=label, n=len(wide), mean_slor=mean,
                                  sd=sd, sem=sem, ci95_low=lo, ci95_high=hi))
            gaps[condition] = wide[condition,'good'] - wide[condition,'bad']
            tests.append(dict(model=name, condition=condition, **paired_stats(gaps[condition])))
        interactions.append(dict(model=name, contrast='fronted_gap_minus_original_gap', **paired_stats(gaps['fronted']-gaps['original'])))
    tests, interactions = pd.DataFrame(tests), pd.DataFrame(interactions)
    for table in (tests, interactions):
        table['p_holm'] = holm(table['p_raw'])
        table['significant_holm_0.05'] = table['p_holm'] < .05
    return pd.DataFrame(means), tests, interactions


def plot_results(means, tests, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [n for n in MODELS if n in means.model.values]
    x = np.arange(len(names))
    colors = {'good':'#377eb8', 'bad':'#e17c36'}
    ymin = min(0., means.ci95_low.min())
    ymax = max(0., means.ci95_high.max())
    margin = max(.1, .12*(ymax-ymin))
    for condition in CONDITIONS:
        fig, ax = plt.subplots(figsize=(8,5))
        for j,label in enumerate(LABELS):
            d = means[(means.condition==condition)&(means.label==label)].set_index('model').loc[names]
            ax.bar(x+(j-.5)*.36, d.mean_slor, width=.36, yerr=d.ci95_high-d.mean_slor,
                   capsize=4, label=label.capitalize(), color=colors[label])
        ax.axhline(0, color='0.4', linewidth=.8)
        ax.set_xticks(x, names)
        ax.set_ylabel('Mean SLOR (natural log / word)')
        ax.set_title(f'{condition.capitalize()} BLiMP adjunct-island sentences')
        ax.set_ylim(ymin-margin, ymax+margin)
        ax.legend(frameon=False)
        fig.text(.5,.015,'Error bars: 95% t confidence intervals for each mean (not paired differences).',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.05,1,1))
        for ext in ('png','pdf'):
            fig.savefig(out / f'slor_{condition}.{ext}', dpi=200)
        plt.close(fig)
    # Directly plot paired effects with intervals; most useful for inference.
    fig, ax = plt.subplots(figsize=(8,5))
    for j,condition in enumerate(CONDITIONS):
        d = tests[tests.condition==condition].set_index('model').loc[names]
        ax.errorbar(x+(j-.5)*.20, d.mean_difference, yerr=d.difference_ci95_high-d.mean_difference,
                    fmt='o', capsize=4, label=condition.capitalize())
    ax.axhline(0, color='0.4', linestyle='--')
    ax.set_xticks(x,names)
    ax.set_ylabel('Mean paired SLOR difference (good − bad)')
    ax.set_title('Adjunct-island preference before and after fronting')
    ax.legend(frameon=False)
    fig.text(.5,.015,'Error bars: 95% unadjusted paired t confidence intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf'):
        fig.savefig(out / f'paired_differences.{ext}', dpi=200)
    plt.close(fig)


def aggregate(args):
    out = Path(args.output_dir)
    paths = [out / f'scores_{name}.csv' for name in args.models]
    metadata = [json.loads((out/f'metadata_{name}.json').read_text()) for name in args.models]
    for key in ('input_sha256','unigram_counts_sha256','n_pairs','dtype','score_eos'):
        if len({m[key] for m in metadata}) != 1:
            raise ValueError(f'Incompatible model runs: {key}')
    scores = pd.concat([pd.read_csv(p, dtype={'pairID':str}, keep_default_na=False) for p in paths], ignore_index=True)
    if set(scores.model) != set(args.models):
        raise ValueError('Unexpected model names in score files')
    means, tests, interactions = summarize(scores)
    if not (tests.n_pairs == metadata[0]['n_pairs']).all():
        raise ValueError('Score count differs from metadata')
    for name,df in [('sentence_scores',scores),('summary_means',means),('paired_tests',tests),('fronting_interaction_tests',interactions)]:
        atomic_csv(df,out / f'{name}.csv')
    plot_results(means,tests,out)
    print(tests[['model','condition','n_pairs','mean_difference','p_raw','p_holm']].to_string(index=False))
    print(f'Wrote tables and figures to {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='data/adjunct_island.jsonl')
    p.add_argument('--output-dir', default='results')
    p.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    p.add_argument('--unigram-corpus', help='External plain UTF-8 text; default NLTK Brown')
    p.add_argument('--alpha', type=float, default=1.)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='auto', help='auto, cpu, cuda or cuda:0')
    p.add_argument('--dtype', choices=['float32','float16','bfloat16'], default='float32')
    p.add_argument('--revision', default='main', help='Hugging Face revision (applied to selected models)')
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--limit', type=int, help='First N pairs only, for a smoke test; use separate output dir')
    p.add_argument('--aggregate-only', action='store_true')
    args = p.parse_args()
    if len(set(args.models)) != len(args.models):
        p.error('Duplicate models')
    if not args.aggregate_only:
        run_scores(args)
    aggregate(args)


if __name__ == '__main__':
    main()
