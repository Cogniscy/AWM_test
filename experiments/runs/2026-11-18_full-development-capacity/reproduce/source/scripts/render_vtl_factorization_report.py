"""Publish descriptive additive-oracle diagnostics without a world-model claim."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_common import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    run=parser.parse_args().run
    summary=json.loads((run/'results/summary.json').read_text(encoding='utf-8'))
    values=[r for r in summary['aggregate'] if r['fold']=='validation']
    plt.rcParams.update({'svg.hashsalt':'AWM-vtl-factorization-20261118','svg.fonttype':'none','pdf.fonttype':42})
    x=np.arange(len(values));fig,ax=plt.subplots(figsize=(8,3.6),layout='constrained')
    ax.bar(x-.18,[r['identity_mse'] for r in values],.36,label='Identity')
    ax.bar(x+.18,[r['contrast_oracle_mse'] for r in values],.36,label='Composite contrast oracle (same-base endpoints)')
    ax.set_xticks(x,[r['target'] for r in values]);ax.set_yscale('log');ax.set_ylabel('Embedding MSE (log scale)')
    ax.set_title('Additive identifiability diagnostic: 4 validation bases');ax.legend(fontsize=8)
    ax.grid(axis='y',alpha=.2);run.joinpath('figures').mkdir(exist_ok=True)
    for suffix in ['svg','pdf']:
        metadata={'Date':None} if suffix=='svg' else {'CreationDate':None,'ModDate':None}
        path=run/'figures'/('additive_oracle.'+suffix);fig.savefig(path,metadata=metadata)
        shutil.copy2(path,ROOT/'paper/figures'/('vtl_additive_oracle.'+suffix))
    plt.close(fig)
    lines=[r'\subsection{Что идентифицирует разнообразие составных endpoints}',
        'После завершения endpoint-only training выполнена отдельная диагностика алгебры эффектов encoder. Для каждой основы и фиксированного noise seed известны составные смещения $d_{AB},d_{AC},d_{BC}$ относительно $E(G(q,u))$. Если эффекты в выбранных координатах аддитивны, полный ранг матрицы составов даёт',
        r'\[\widehat d_A=\tfrac12(d_{AB}+d_{AC}-d_{BC}),\quad \widehat d_B=\tfrac12(d_{AB}+d_{BC}-d_{AC}),\quad \widehat d_C=\tfrac12(d_{AC}+d_{BC}-d_{AB}).\]',
        'Истинные атомарные targets использованы здесь только для posthoc-диагностики; обучение T не повторялось. Контрасты используют настоящие составные endpoints той же оцениваемой основы. Поэтому это oracle-проверка аддитивного объяснения, а не deployable predictor и не честная оценка переноса на неизвестное состояние. Для ABC oracle равен исходному вектору плюс половина суммы трёх составных смещений.',
        r'\begin{table}[!ht]\centering\begin{tabular}{lrrr}\toprule',
        r'Target & Identity MSE & Contrast oracle MSE & Отношение \\ \midrule']
    for row in values:
        lines.append(f"{row['target']} & {row['identity_mse']:.8f} & {row['contrast_oracle_mse']:.8f} & {row['ratio_of_mean_mse']:.3f} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Четыре validation-основы; отношение средних ошибок, без подтверждающих интервалов.}\end{table}',
        r'\begin{figure}[!ht]\centering\includegraphics[width=\linewidth]{figures/vtl_additive_oracle.pdf}\caption{Большой TCY-эффект и слабый JA-эффект требуют отдельных относительных оценок.}\end{figure}',
        'Для TCY и ABC контраст существенно точнее identity, но для слабого JA-эффекта ошибка контраста примерно в 17,9 раза больше ошибки identity. Полного ранга составов недостаточно, чтобы считать произвольные атомарные механизмы восстановленными: примесь взаимодействий способна доминировать над малым эффектом. Средний atomic MSE по A/B/C скрывал бы эту асимметрию.',
        'Сохранены также конечные разности всех порядков на Boolean cube: например, $I_{AB}=z_{AB}-z_A-z_B+z_0$, а $I_{ABC}=z_{ABC}-z_{AB}-z_{AC}-z_{BC}+z_A+z_B+z_C-z_0$. Они описывают нелинейность конкретного E-представления при выбранных величинах вмешательств. Их значения зависят от координат, L2-нормировки и масштаба действий; они не являются инвариантным доказательством физической причинной структуры.',
        r'Источник: runs/2026-11-18\_vtl-factorization-diagnostic, таблицы по каждой основе/шуму и всем взаимодействиям. Два train-noise seed сначала усреднены внутри основы; независимых основ остаётся 12 train и 4 validation. Новый final test не открывался; C1--C4 и H4 не принимаются по этой диагностике.'])
    (ROOT/'paper/sections/vtl_factorization.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('Rendered additive-oracle limits and per-action scales.')


if __name__=='__main__':main()
