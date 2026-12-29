"""Render the two single-head development screens from inside glass/."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from families import seeds


def render():
    effects = np.zeros((2, 12, 12))
    for seed in seeds:
        with open(f'BTR-{seed}.csv') as f:
            for row in csv.DictReader(f):
                h = int(row['head'])
                if h < 12:
                    cell = ('BT'.index(row['task']), int(row['layer']), h)
                    effects[cell] += 100 * float(row['drop']) / float(row['base']) / len(seeds)
    panels = json.loads(Path('panels.json').read_text())
    lo, hi = effects.min(), effects.max()
    colors = LinearSegmentedColormap.from_list('margin', [
        (0, '#f7c194'), (-lo/(hi-lo), '#f5f7fa'), (1, '#00486a')])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.9))
    fig.subplots_adjust(top=.83, bottom=.22, wspace=.24, left=.075, right=.98)
    for ax, matrix, title in zip(axes, effects, ('Subject → starting category', 'Starting category → successor')):
        im = ax.imshow(matrix, cmap=colors, vmin=lo, vmax=hi)
        ax.set(xticks=range(12), yticks=range(12), xlabel='Head', ylabel='Layer')
        ax.set_title(title, pad=10)
        ax.tick_params(length=0, labelsize=9)
        for group, label in zip(('bind', 'walk', 'shared'), 'BTS'):
            for layer, head in panels[group]:
                ax.text(head, layer, label, ha='center', va='center', weight='bold',
                        color='white' if matrix[layer, head] > .55*hi else '#162536')
    fig.suptitle('Single-head swaps across three BTR checkpoints', weight='bold', fontsize=15)
    fig.text(.5, .91, 'B   Binding        T   Traversal        S   Shared', ha='center')
    fig.colorbar(im, cax=fig.add_axes([.22,.103,.56,.023]), orientation='horizontal',
                 label='Mean decrease in logit margin (% of baseline, development set)')
    fig.savefig('circuit-map.png', dpi=145)


if __name__ == '__main__':
    render()
