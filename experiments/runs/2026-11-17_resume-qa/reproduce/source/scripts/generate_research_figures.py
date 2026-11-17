"""Generate lightweight vector figures from retained audit tables, no model results."""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from research_common import ROOT, environment, save_json

RUN = ROOT / 'experiments/runs/2026-11-16_corpus-audit'


def save(fig, name):
    destination = RUN / 'figures'
    destination.mkdir(parents=True, exist_ok=True)
    paper = ROOT / 'paper/figures'
    paper.mkdir(parents=True, exist_ok=True)
    for extension in ('svg', 'pdf'):
        path = destination / f'{name}.{extension}'
        metadata = {'Creator': 'AWM research figures', 'Date': None} if extension == 'svg' else {
            'Creator': 'AWM research figures', 'CreationDate': None, 'ModDate': None}
        fig.savefig(path, bbox_inches='tight', metadata=metadata)
        shutil.copy2(path, paper / path.name)
    plt.close(fig)


def main():
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none', 'svg.hashsalt': 'AWM-2026-11-16', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    with (RUN / 'tables/speakers.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    names = [row['speaker'] for row in rows]
    hours = [float(row['duration_seconds']) / 3600 for row in rows]
    bars = ax.barh(names, hours, color='#326788')
    ax.invert_yaxis()
    ax.set_xlabel('Hours of audio in the local CORPRES archive')
    ax.set_xlim(0, max(hours) * 1.16)
    ax.bar_label(bars, labels=[f'{x:.2f}' for x in hours], padding=3, fontsize=9)
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, 'corpus_hours')
    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis('off')
    boxes = [(0.1, 'Frozen encoder\nE(x) → z₀'), (3.4, 'Shared predictor\nzₜ₊₁ = Fθ(zₜ, aₜ)'),
             (6.7, 'Final embedding\nMSE + frozen probe')]
    for left, label in boxes:
        patch = FancyBboxPatch((left, .75), 2.8, 1.2, boxstyle='round,pad=0.08',
                               facecolor='#edf4f8', edgecolor='#326788', linewidth=1)
        ax.add_patch(patch)
        ax.text(left+1.4, 1.35, label, ha='center', va='center')
    for left, right in [(2.95,3.3),(6.25,6.6)]:
        ax.add_patch(FancyArrowPatch((left,1.35),(right,1.35),arrowstyle='-|>',mutation_scale=12,color='#344854'))
    ax.annotate('repeat for a₁, …, aK', xy=(4.8,2), xytext=(4.8,2.55),ha='center',
                arrowprops={'arrowstyle':'->','color':'#344854'})
    ax.text(5,.12,'Planned experiment; no predictor training results yet',ha='center',fontsize=9,color='#5b626a')
    save(fig, 'planned_pipeline')
    save_json(RUN / 'results/figure_environment.json', environment())
    tables = ROOT / 'paper/tables'
    tables.mkdir(parents=True, exist_ok=True)
    lines = ['\\begin{tabular}{lrr}', '\\toprule', 'Диктор & WAV & Часы \\\\', '\\midrule']
    lines.extend(f'{row["speaker"]} & {int(row["wav_files"]):,} & {float(row["duration_seconds"])/3600:.3f} \\\\' for row in rows)
    lines.extend(['\\bottomrule','\\end{tabular}'])
    (tables / 'corpus_speakers.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Saved two SVG/PDF figure pairs and the corpus table.')


if __name__ == '__main__':
    main()
