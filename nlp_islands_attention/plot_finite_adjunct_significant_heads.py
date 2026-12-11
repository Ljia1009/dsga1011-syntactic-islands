#!/usr/bin/env python3
"""Plot saved finite-adjunct attention significance decisions without model inference.

Run from the HPC project root, after the attention stage has finished:
    python plot_finite_adjunct_significant_heads.py
For a non-default run:
    python plot_finite_adjunct_significant_heads.py --results-dir MY_RESULTS
Reads attention/all_head_statistics.csv; does not recalculate tests or change data.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

MODELS = ('gpt2-small', 'gpt2-medium', 'pythia-410m')
COLORS = ('#eeeeee', '#238443')


def read_masks(path):
    """Use the existing joint Holm-corrected significance flag, not raw p-values."""
    by_model = {name: {} for name in MODELS}
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        required = {'model', 'layer', 'head', 'significant'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Missing columns: ' + ', '.join(sorted(required - set(reader.fieldnames or []))))
        for row in reader:
            name = row['model']
            if name not in by_model:
                raise ValueError('Unexpected model: ' + name)
            layer, head = int(row['layer']), int(row['head'])
            flag = row['significant'].strip().lower()
            if flag not in ('true', 'false', '1', '0'):
                raise ValueError('Invalid significant flag: ' + repr(flag))
            if min(layer, head) < 0 or (layer, head) in by_model[name]:
                raise ValueError('Invalid or duplicate head index: {} L{} H{}'.format(name, layer, head))
            by_model[name][layer, head] = flag in ('true', '1')
    masks = {}
    for name, cells in by_model.items():
        if not cells:
            raise ValueError('No saved statistics for ' + name)
        dims = (max(l for l, h in cells) + 1, max(h for l, h in cells) + 1)
        if len(cells) != dims[0] * dims[1]:
            raise ValueError('Incomplete layer/head grid for ' + name)
        mask = np.zeros(dims, dtype=int)
        for (layer, head), significant in cells.items():
            mask[layer, head] = int(significant)
        masks[name] = mask
    return masks


def draw(ax, name, mask):
    n_layers, n_heads = mask.shape
    cmap = ListedColormap(COLORS)
    ax.imshow(mask, origin='lower', aspect='equal', interpolation='nearest',
              cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5], cmap.N))
    ax.set_title('{}: {} / {} significant heads'.format(name, int(mask.sum()), mask.size), fontsize=11)
    ax.set_xlabel('Head (0-based)')
    ax.set_ylabel('Layer (0-based)')
    ax.set_xticks(np.arange(n_heads))
    ax.set_yticks(np.arange(n_layers))
    ax.tick_params(axis='both', labelsize=8, length=0)
    ax.set_xticks(np.arange(-.5, n_heads, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n_layers, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.65)
    ax.tick_params(which='minor', bottom=False, left=False)


def save(fig, dest, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(dest / (stem + '.' + ext), dpi=220, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', default='finite_adjunct_balanced_results',
                        help='Run directory containing the attention/ subdirectory')
    args = parser.parse_args()
    dest = Path(args.results_dir) / 'attention'
    path = dest / 'all_head_statistics.csv'
    if not path.is_file():
        parser.error('Cannot find {}. Complete the attention stage first or specify --results-dir.'.format(path))
    try:
        masks = read_masks(path)
    except ValueError as exc:
        parser.error(str(exc))
    alpha_text = ''
    metadata = dest / 'metadata.json'
    if metadata.is_file():
        alpha = json.loads(metadata.read_text()).get('alpha')
        if isinstance(alpha, (float, int)) and 0 < alpha < 1:
            alpha_text = ' (alpha = {:g})'.format(alpha)
    title = 'Finite adjuncts | Final period to inserted target\nGood > bad: one-sided paired tests, joint Holm correction' + alpha_text
    legend = [Patch(facecolor=COLORS[1], label='Significant positive difference'),
              Patch(facecolor=COLORS[0], edgecolor='#cccccc', label='Not significant')]
    for name, mask in masks.items():
        fig, ax = plt.subplots(figsize=(max(6.8, mask.shape[1]*.34+2),
                                        max(6.4, mask.shape[0]*.34+2)))
        draw(ax, name, mask)
        fig.suptitle(title, fontsize=11, y=.98)
        fig.legend(handles=legend, loc='lower center', ncol=2, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .06, 1, .9))
        save(fig, dest, 'significant_heads_' + name)
        print('{}: {} / {} significant heads'.format(name, int(mask.sum()), mask.size))
    fig, axes = plt.subplots(1, 3, figsize=(16, 9))
    for ax, name in zip(axes, MODELS):
        draw(ax, name, masks[name])
    fig.suptitle(title, fontsize=14, y=.97)
    fig.legend(handles=legend, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .06, 1, .89))
    save(fig, dest, 'significant_heads_all_models')
    print('Saved individual and combined PNG/PDF maps in {}'.format(dest))


if __name__ == '__main__':
    main()
