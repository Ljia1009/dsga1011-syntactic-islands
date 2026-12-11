#!/usr/bin/env python3
"""Compare finite-adjunct and complex-NP attention heads in both directions.

Run from the project root, after both attention experiments have completed:
    python compare_island_attention_heads.py
Uses only saved NPZ/CSV files; no GPU, transformers, or model inference required.
The original results are not modified. Python 3.8+ compatible syntax.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

MODELS = {'gpt2-small': (12, 12), 'gpt2-medium': (24, 16), 'pythia-410m': (24, 16)}
DATASETS = ('finite_adjunct', 'complex_np')
NAMES = {'finite_adjunct': 'Finite adjuncts', 'complex_np': 'Complex NPs'}
DIRECTIONS = ('good_gt_bad', 'bad_gt_good')
KEY = ('model', 'layer', 'head')


def read_attention(path, dims):
    if not path.is_file():
        raise FileNotFoundError('Missing saved attention array: {}. Check your results-directory arguments.'.format(path))
    with np.load(path, allow_pickle=False) as f:
        for field in ('attention', 'pair_ids', 'labels', 'layer_indices', 'head_indices'):
            if field not in f:
                raise ValueError('{}: missing {}'.format(path, field))
        arr = np.asarray(f['attention'], dtype=np.float64)
        ids = f['pair_ids'].astype(str)
        if arr.ndim != 4 or arr.shape[1:] != (2,) + dims or arr.shape[0] < 2:
            raise ValueError('{}: expected [pair, 2, {}, {}], n >= 2, got {}'.format(path, *dims, arr.shape))
        if list(f['labels'].astype(str)) != ['good', 'bad']:
            raise ValueError('{}: label order must be good, bad'.format(path))
        if not np.array_equal(f['layer_indices'], np.arange(dims[0])) or not np.array_equal(f['head_indices'], np.arange(dims[1])):
            raise ValueError('{}: unexpected head/layer indexing'.format(path))
        if ids.shape != (len(arr),) or len(set(ids)) != len(arr):
            raise ValueError('{}: invalid or duplicate pair IDs'.format(path))
    if not np.isfinite(arr).all() or arr.min() < -1e-6 or arr.max() > 1 + 1e-6:
        raise ValueError('{}: nonfinite or out-of-range attention weights'.format(path))
    return arr, set(ids)


def head_tests(arr):
    """Two opposite one-sided paired t-tests; same conservative constant policy as earlier analysis."""
    d = arr[:, 0] - arr[:, 1]
    n = len(d)
    mean = d.mean(axis=0)
    sd = d.std(axis=0, ddof=1)
    se = sd / np.sqrt(n)
    constant = np.all(d == d[0], axis=0) | (se == 0)
    t = np.divide(mean, se, out=np.zeros_like(mean), where=~constant)
    pg = np.where(constant, 1., stats.t.sf(t, n-1))
    pb = np.where(constant, 1., stats.t.cdf(t, n-1))
    half = stats.t.ppf(.975, n-1) * se
    return dict(mean_good=arr[:, 0].mean(0), mean_bad=arr[:, 1].mean(0),
                mean_difference_good_minus_bad=mean, sd_difference=sd,
                t_good_minus_bad=t, p_raw_good_gt_bad=pg, p_raw_bad_gt_good=pb,
                ci95_low_good_minus_bad=mean-half, ci95_high_good_minus_bad=mean+half,
                cohens_dz_good_minus_bad=np.divide(mean, sd, out=np.full_like(mean, np.nan), where=~constant),
                constant_difference=constant)


def holm(p):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Invalid p-values')
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order] * (len(p)-np.arange(len(p)))))
    return out


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def mask_grid(records, dataset, model, direction):
    mask = np.zeros(MODELS[model], dtype=bool)
    for r in records:
        if r['dataset'] == dataset and r['model'] == model:
            mask[r['layer'], r['head']] = r['significant_'+direction]
    return mask


def plot_maps(masks, counts, direction, dest, stem, subtitle):
    """One row per model, two dataset maps and an overlap map."""
    green = '#238443' if direction == 'good_gt_bad' else '#9b3a6c'
    grey = '#eeeeee'
    overlap_colors = [grey, '#4477aa', '#e69f00', green]
    fig, axes = plt.subplots(3, 3, figsize=(15, 14))
    for i, (model, dims) in enumerate(MODELS.items()):
        f, c = (masks[d, model] for d in DATASETS)
        both = f & c
        for j, (grid, colors, title) in enumerate([
                (f.astype(int), [grey, green], 'Finite adjuncts: {}/{} (n={})'.format(f.sum(), f.size, counts['finite_adjunct', model])),
                (c.astype(int), [grey, green], 'Complex NPs: {}/{} (n={})'.format(c.sum(), c.size, counts['complex_np', model])),
                (f.astype(int)+2*c.astype(int), overlap_colors, 'Overlap: {} shared heads'.format(both.sum()))]):
            ax = axes[i, j]
            cmap = ListedColormap(colors)
            ax.imshow(grid, origin='lower', aspect='equal', interpolation='nearest', cmap=cmap,
                      norm=BoundaryNorm(np.arange(len(colors)+1)-.5, cmap.N))
            ax.set_title(model+' | '+title, fontsize=10, pad=7)
            ax.set_xlabel('Head (0-based)', fontsize=9)
            ax.set_ylabel('Layer (0-based)', fontsize=9)
            ax.set_xticks(np.arange(dims[1])); ax.set_yticks(np.arange(dims[0]))
            ax.tick_params(labelsize=7, length=0)
            ax.set_xticks(np.arange(-.5, dims[1], 1), minor=True)
            ax.set_yticks(np.arange(-.5, dims[0], 1), minor=True)
            ax.grid(which='minor', color='white', linewidth=.55)
            ax.tick_params(which='minor', bottom=False, left=False)
            for spine in ax.spines.values():
                spine.set_color('#bbbbbb')
    label = 'Good > bad' if direction == 'good_gt_bad' else 'Bad > good'
    fig.suptitle('Period-to-target attention | '+label+'\n'+subtitle, fontsize=15, y=.985)
    fig.legend(handles=[Patch(facecolor=grey, edgecolor='#bbbbbb', label='Not significant'),
                        Patch(facecolor=green, label='Significant (dataset maps) / both (overlap)'),
                        Patch(facecolor=overlap_colors[1], label='Finite only (overlap)'),
                        Patch(facecolor=overlap_colors[2], label='Complex NP only (overlap)')],
               loc='lower center', ncol=2, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0,.055,1,.94), h_pad=1.2, w_pad=1.0)
    for ext in ('png', 'pdf'):
        fig.savefig(dest/(stem+'.'+ext), dpi=200, bbox_inches='tight')
    plt.close(fig)


def previous_masks(path):
    masks = {m: np.zeros(dims, dtype=bool) for m, dims in MODELS.items()}
    seen = set()
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if not set(KEY+('significant',)).issubset(reader.fieldnames or []):
            raise ValueError('Missing significance columns in '+str(path))
        for row in reader:
            m, l, h = row['model'], int(row['layer']), int(row['head'])
            if m not in MODELS or not (0 <= l < MODELS[m][0] and 0 <= h < MODELS[m][1]) or (m,l,h) in seen:
                raise ValueError('Invalid or duplicate head in '+str(path))
            flag = row['significant'].strip().lower()
            if flag not in ('true','false','0','1'):
                raise ValueError('Invalid significance flag in '+str(path))
            masks[m][l,h] = flag in ('true','1')
            seen.add((m,l,h))
    if len(seen) != sum(a*b for a,b in MODELS.values()):
        raise ValueError('Incomplete head grid in '+str(path))
    return masks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--finite-results-dir', default='finite_adjunct_balanced_results', help='Finite run directory (contains attention/) or attention/ itself')
    p.add_argument('--complex-results-dir', default='declarative_attention_results', help='Earlier declarative attention run directory')
    p.add_argument('--output-dir', default='island_attention_comparison_results')
    p.add_argument('--alpha', type=float, default=.05)
    p.add_argument('--skip-previous-map', action='store_true', help='Do not read original significance CSVs')
    args = p.parse_args()
    if not 0 < args.alpha < 1:
        p.error('--alpha must be between 0 and 1')
    finite = Path(args.finite_results_dir)
    if (finite/'attention').is_dir():
        finite = finite/'attention'
    complex_dir = Path(args.complex_results_dir)
    dest = Path(args.output_dir)
    if dest.resolve() in (finite.resolve(), complex_dir.resolve()):
        p.error('Use a separate output directory to preserve the original results')
    counts, ids, records = {}, {}, []
    sources = {}
    for m, dims in MODELS.items():
        for dataset, path in [('finite_adjunct', finite/('attention_'+m+'.npz')),
                              ('complex_np', complex_dir/('attention_'+m+'_complex_np.npz'))]:
            arr, pair_ids = read_attention(path, dims)
            if dataset in ids and pair_ids != ids[dataset]:
                raise ValueError('Models used different pair IDs within '+dataset+'; check run directories')
            ids[dataset] = pair_ids
            counts[dataset,m] = len(arr)
            sources[dataset+'/'+m] = str(path)
            result = head_tests(arr)
            for l,h in np.ndindex(dims):
                row = dict(dataset=dataset, model=m, layer=l, head=h, n=len(arr), df=len(arr)-1)
                row.update({k:v[l,h].item() for k,v in result.items()})
                records.append(row)
    # One family for every dataset x head x model x direction. No selection by prior significance.
    raw = [r['p_raw_'+direction] for r in records for direction in DIRECTIONS]
    corrected = holm(raw).reshape(len(records), 2)
    for r, adjusted in zip(records, corrected):
        for direction, value in zip(DIRECTIONS, adjusted):
            r['p_holm_'+direction] = float(value)
            sign = 1 if direction == 'good_gt_bad' else -1
            r['significant_'+direction] = bool(value <= args.alpha and sign*r['mean_difference_good_minus_bad'] > 0)
    dest.mkdir(parents=True, exist_ok=True)
    fields = list(records[0])
    write_csv(dest/'all_head_statistics.csv', records, fields)
    by_key = {(r['dataset'], r['model'], r['layer'], r['head']):r for r in records}
    summary = []
    for direction in DIRECTIONS:
        selected = [r for r in records if r['significant_'+direction]]
        selected.sort(key=lambda r:r['p_holm_'+direction])
        write_csv(dest/('significant_'+direction+'.csv'), selected, fields)
        masks = {(d,m):mask_grid(records,d,m,direction) for d in DATASETS for m in MODELS}
        shared = []
        for m, dims in MODELS.items():
            f,c = (masks[d,m] for d in DATASETS)
            summary.append(dict(direction=direction, model=m, n_heads=f.size, finite_n_pairs=counts['finite_adjunct',m], complex_np_n_pairs=counts['complex_np',m],
                                finite_significant=int(f.sum()), complex_np_significant=int(c.sum()), both_significant=int((f&c).sum()),
                                finite_only=int((f&~c).sum()), complex_np_only=int((c&~f).sum()), neither=int((~f&~c).sum())))
            for l,h in np.argwhere(f&c):
                row = dict(model=m,layer=int(l),head=int(h),direction=direction)
                for d in DATASETS:
                    rr = by_key[d,m,l,h]
                    for col in ('n','mean_good','mean_bad','mean_difference_good_minus_bad','p_raw_'+direction,'p_holm_'+direction):
                        row[d+'_'+col] = rr[col]
                shared.append(row)
        shared_fields = ['model','layer','head','direction'] + [d+'_'+col for d in DATASETS for col in ('n','mean_good','mean_bad','mean_difference_good_minus_bad','p_raw_'+direction,'p_holm_'+direction)]
        write_csv(dest/('significant_both_'+direction+'.csv'), shared, shared_fields)
        plot_maps(masks, counts, direction, dest, 'comparison_'+direction,
                  'Joint Holm correction: {:,} directional tests | alpha = {:g}'.format(len(raw),args.alpha))
    write_csv(dest/'head_counts.csv', summary, list(summary[0]))
    prior_status = 'Skipped by request'
    if not args.skip_previous_map:
        paths = (finite/'all_head_statistics.csv', complex_dir/'complex_np_tests.csv')
        if all(x.is_file() for x in paths):
            try:
                old = {(d,m):v for d,path in zip(DATASETS,paths) for m,v in previous_masks(path).items()}
                plot_maps(old, counts, 'good_gt_bad', dest, 'comparison_good_gt_bad_previous',
                          'Original saved significance flags | Different correction families; historical comparison')
                prior_status = 'Saved original positive decisions without recomputation'
            except ValueError as exc:
                prior_status = 'Skipped original comparison: '+str(exc)
        else:
            prior_status = 'Skipped original comparison; missing '+', '.join(str(x) for x in paths if not x.is_file())
    (dest/'metadata.json').write_text(json.dumps(dict(alpha=args.alpha, family_size=len(raw), sources=sources,
         stats='One-sided paired t-tests in both directions; one Holm family across both datasets, all models, all heads and directions; constant differences p=1; unadjusted two-sided 95% t CIs for good minus bad',
         indexing='zero-based; attention weights on 0-1 scale; positive difference = good > bad', previous_map=prior_status),indent=2),encoding='utf-8')
    for r in summary:
        print('{direction:12s} {model:12s} finite={finite_significant:3d} complex={complex_np_significant:3d} shared={both_significant:3d}'.format(**r))
    print(prior_status)
    print('Saved comparison figures and tables in '+str(dest))


if __name__ == '__main__':
    main()
