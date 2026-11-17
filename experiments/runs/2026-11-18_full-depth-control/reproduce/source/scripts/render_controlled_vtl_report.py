"""Publish the completed controlled-noise pilot, including negative controls/results."""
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
    parser.add_argument('--run',type=Path,default=ROOT/'experiments/runs/2026-11-17_controlled-vtl-training-v2')
    run=parser.parse_args().run
    rows=json.loads((run/'results/aggregate.json').read_text())
    observer=json.loads((run/'results/acoustic_readout.json').read_text())
    plt.rcParams.update({'svg.hashsalt':'AWM-controlled-20261118','svg.fonttype':'none','pdf.fonttype':42})
    kinds=['atomic','known_set_new_base','unseen_ABC'];labels=['Hidden atoms','Known sets / new bases','New ABC / length 3']
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    names=['identity','shared_action_shift','no_action','fixed_path','variable_paths','action_only']
    for i,name in enumerate(names):
        width=0 if name in ['identity','shared_action_shift'] else 64
        selected=[next(r for r in rows if r['model']==name and r['width']==width and r['kind']==kind) for kind in kinds]
        ax.errorbar(np.arange(3)+(i-2.5)*.025,[r['mse_mean'] for r in selected],
            yerr=[r['mse_sd_over_seeds'] for r in selected],marker='o',capsize=2,label=name)
    ax.set(xticks=np.arange(3),xticklabels=labels,ylabel='Validation embedding MSE',title='Controlled VTL development pilot: only 4 validation bases')
    ax.grid(alpha=.2);ax.legend(fontsize=7)
    (run/'figures').mkdir(exist_ok=True)
    for suffix in ['svg','pdf']:
        metadata={'Date':None} if suffix=='svg' else {'CreationDate':None,'ModDate':None}
        fig.savefig(run/'figures'/('controlled_transfer.'+suffix),metadata=metadata)
        shutil.copy2(run/'figures'/('controlled_transfer.'+suffix),ROOT/'paper/figures'/('controlled_vtl_transfer.'+suffix))
    plt.close(fig)
    lines=[r'\section{Обучение по составам с независимыми атомарными targets}',
        'Подготовлены 224 синтетических состояния: 16 непрерывных геометрических основ, восемь сочетаний LP/TCY/JA, два noise seed для 12 train-основ и новый seed для четырёх validation-основ. Для всех состояний повторная генерация в случайном порядке дала точное совпадение PCM. Это проверяет reset/coupling на фактически используемом домене.',
        'Предиктор обучался только на 72 парах исходное состояние -- конечное состояние AB/AC/BC; использованы 24 source anchors. Истинные атомарные и промежуточные E-векторы не входят в loss. Матрица этих трёх составов имеет ранг 3, что достаточно для идентификации средних аддитивных сдвигов, но не произвольной нелинейной факторизации.',
        'Выполнены 24 CPU fits: ширины 16/64, четыре режима, три seed, 1000 full-batch updates Adam с learning rate 0.001. Проверяются атомарные A/B/C, знакомые пары на новых основах и не виденная ABC с шестью порядками. True intermediate не подаётся вместо собственного предсказания.',
        r'\begin{table}[!ht]\centering\begin{tabular}{lrrr}\toprule',
        r'Модель & Атомарные & Знакомые пары & ABC \\ \midrule']
    for name in names:
        width=0 if name in ['identity','shared_action_shift'] else 64
        values=[next(r['mse_mean'] for r in rows if r['model']==name and r['width']==width and r['kind']==kind) for kind in kinds]
        lines.append(name.replace('_',' ')+f" & {values[0]:.6f} & {values[1]:.6f} & {values[2]:.6f} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Controlled VTL pilot; для MLP ширина 64 и среднее трёх seeds.}\end{table}',
        r'\begin{figure}[!ht]\centering\includegraphics[width=\linewidth]{figures/controlled_vtl_transfer.pdf}\caption{SD по seeds не заменяет независимых validation-основ.}\end{figure}',
        'Вариация путей улучшила точечную оценку атомарного MSE относительно fixed paths, однако ABC уступает no-action контролю; fixed-path ABC также хуже identity. Поэтому низкий training endpoint loss не означает освоения правильных атомарных механизмов или переноса на более длинные композиции.',
        'ABC одновременно меняет состав и длину пути; validation также меняет основу и noise seed. Этот совместный stress test не изолирует причину ошибки. Для подтверждающего эксперимента нужны раздельные оси состава, длины, состояния и шума, больше независимых основ и заранее фиксированные допуски. Четыре основы не превращаются в большую выборку через seeds и перестановки.',
        'Независимый линейный readout калиброван только по разрешённым train-наблюдениям (000 и составные endpoints), без скрытых атомарных целей. Он оценивает три requested geometry параметра, log RMS и спектральный центроид из PCM. Регуляризация фиксирована до оценки.'])
    names_fields=observer['fields'];rmse=observer['real_target_normalized_rmse'];baseline=observer['constant_train_mean_normalized_rmse']
    for name,a,b in zip(names_fields,rmse,baseline):
        lines.append(f"{name.replace('_',' ')}: normalized RMSE на настоящих E-targets {a:.3f}, у постоянного train mean {b:.3f}.")
    lines.extend(['Для ряда характеристик observer хуже постоянного baseline, особенно для центроида; его нельзя считать валидированным измерителем физических свойств предсказанных embeddings. Это не доказательство отсутствия информации в encoder: проверен один слабый линейный observer на малой выборке.',
        'Итог стадии --- технически воспроизводимый интервенционный pipeline и отрицательные/неопределённые development-результаты. Критерии C1--C4 не приняты; положительный статус акустической модели мира не заявляется. Геометрические операции VTL не переносятся автоматически на фонологические операции CORPRES; H5 остаётся вне текущего исследования.'])
    (ROOT/'paper/sections/controlled_vtl_results.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('Rendered controlled-intervention pilot with negative conclusions.')


if __name__=='__main__':main()
