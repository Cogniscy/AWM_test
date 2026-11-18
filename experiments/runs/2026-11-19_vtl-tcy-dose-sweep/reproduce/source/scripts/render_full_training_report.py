"""Aggregate the completed full-development grid and publish capacity diagnostics."""
import argparse
import collections
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_common import ROOT,save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--depth-run',type=Path,required=True)
    args=parser.parse_args();run=args.run
    summary=json.loads((run/'results/summary.json').read_text(encoding='utf-8'))
    posthoc=json.loads((run/'results/posthoc_controls.json').read_text(encoding='utf-8'))
    readout=json.loads((run/'results/readout.json').read_text(encoding='utf-8'))
    pair_qa=json.loads((run/'results/pair_qa.json').read_text(encoding='utf-8'))
    integrity=json.loads((run/'results/pair_integrity.json').read_text(encoding='utf-8'))
    collision=json.loads((run/'results/training_collision_floor.json').read_text(encoding='utf-8'))
    depth=json.loads((args.depth_run/'results/summary.json').read_text(encoding='utf-8'))
    depth_check=json.loads((args.depth_run/'results/posthoc_controls.json').read_text(encoding='utf-8'))
    assert posthoc['checkpoint_metrics_reproduced'] and not summary['final_test_evaluated']
    assert depth_check['checkpoint_metrics_reproduced'] and not depth['final_test_evaluated']
    conditions=['no_action','fixed_path','variable_paths','action_only'];experiments=['application','composition']
    groups=collections.defaultdict(list)
    for row in summary['metrics']:groups[row['experiment'],row['model'],row['width']].append(row)
    aggregate=[]
    for (experiment,model,width),rows in sorted(groups.items()):
        result={'experiment':experiment,'model':model,'width':width,'parameters':rows[0]['parameters'],'seeds':len(rows)}
        for metric in ['mse','phoneme_error','intermediate_phoneme_error']:
            values=np.array([r[metric] for r in rows]);result[metric+'_mean']=float(values.mean())
            result[metric+'_sd']=float(values.std(ddof=1)) if len(values)>1 else 0.
        aggregate.append(result)
    with (run/'tables/aggregate.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(aggregate[0]));writer.writeheader();writer.writerows(aggregate)
    save_json(run/'results/aggregate.json',aggregate)
    matched=[]
    for row in depth['metrics']:
        if row['model'] not in ['fixed_path','variable_paths']:continue
        before=next(r for r in summary['metrics'] if r['experiment']==row['experiment'] and r['model']==row['model'] and r['width']==row['width'] and r['seed']==row['seed'])
        match={key:row[key] for key in ['experiment','model','width','seed']}
        for metric in ['parameters','mse','phoneme_error','intermediate_phoneme_error']:
            match['depth1_'+metric]=before[metric];match['depth2_'+metric]=row[metric]
        matched.append(match)
    with (run/'tables/matched_depth.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(matched[0]));writer.writeheader();writer.writerows(matched)
    plt.rcParams.update({'svg.hashsalt':'AWM-full-development-20261118','svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for column,experiment in enumerate(experiments):
        symbolic=next(r for r in posthoc['controls'] if r['experiment']==experiment)
        for row_index,metric in enumerate(['mse','phoneme_error']):
            ax=axes[row_index,column]
            for condition in conditions:
                rows=sorted([r for r in aggregate if r['experiment']==experiment and r['model']==condition],key=lambda r:r['parameters'])
                scale=100 if metric=='phoneme_error' else 1
                ax.errorbar([r['parameters'] for r in rows],[scale*r[metric+'_mean'] for r in rows],
                    yerr=[scale*r[metric+'_sd'] for r in rows],marker='o',capsize=3,label=condition)
            ax.axhline(symbolic[metric]*scale,color='black',ls='--',label='Predicted-class symbolic prototype')
            oracle=next(r for r in summary['metrics'] if r['experiment']==experiment and r['model']=='oracle_train_prototype')
            ax.axhline(oracle[metric]*scale,color='gray',ls=':',label='True-class prototype (oracle)')
            ax.set_xscale('log');ax.grid(alpha=.2);ax.set_title(experiment)
            ax.set_xlabel('Trainable parameters');ax.set_ylabel('MSE' if metric=='mse' else 'Phoneme error (%)')
    axes[0,0].legend(fontsize=7);fig.suptitle('Full CORPRES development folds; mean +/- seed SD; final test sealed')
    run.joinpath('figures').mkdir(exist_ok=True)
    def export(figure,name):
        for suffix in ['svg','pdf']:
            metadata={'Date':None} if suffix=='svg' else {'CreationDate':None,'ModDate':None}
            path=run/'figures'/(name+'.'+suffix);figure.savefig(path,metadata=metadata)
            shutil.copy2(path,ROOT/'paper/figures'/('full_'+name+'.'+suffix))
        plt.close(figure)
    export(fig,'capacity')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for condition in conditions:
        rows=sorted([r for r in aggregate if r['experiment']=='composition' and r['model']==condition],key=lambda r:r['parameters'])
        ax.errorbar([r['parameters'] for r in rows],[100*r['intermediate_phoneme_error_mean'] for r in rows],
            yerr=[100*r['intermediate_phoneme_error_sd'] for r in rows],marker='o',capsize=3,label=condition)
    ax.set_xscale('log');ax.set_xlabel('Trainable parameters');ax.set_ylabel('Intermediate phoneme error (%)')
    ax.set_title('Free rollout; intermediate targets never used in training');ax.grid(alpha=.2);ax.legend(fontsize=8)
    export(fig,'intermediate')
    lines=[r'\section{Полноразмерная development-серия ёмкости}',
        f"Завершены {summary['fits']} CUDA fits depth1: ширины 64/128/256, четыре режима, seeds 17/42/2026, по 1500 updates Adam lr0.001 с batch256. Дополнительно выполнены {depth['fits']} fits depth2 на ширинах 64/256 для fixed/variable paths с seed17. Readout обучен 3000 updates только по train, затем заморожен; accuracy на настоящих validation-сегментах {100*readout['validation_accuracy']:.2f}\\%, macro {100*readout['macro_accuracy']:.2f}\\%. Это новый evaluator, а не исторический classifier магистерской.",
        'Source/target имеют одного диктора, но разные WAV и text families. Конечные пары и бюджеты updates совпадают между режимами; variable-path меняет только допустимый порядок. Предиктор общий для шагов, loss только конечный, intermediate labels используются лишь в диагностике. При одинаковой ширине объявленное число параметров во всех режимах одинаково: no-action зануляет code, сохраняя ту же архитектуру; его входные веса действия не используются. Изменение depth меняет ёмкость; depth2 имеет только один seed.',
        'Readout и все checkpoints повторно загружены, их SHA256 проверены, конечные и промежуточные метрики сверены. Final test не загружен и не использован для выбора сети. Symbolic baseline берёт предсказанный исходный класс, применяет таблицу действий и возвращает train-прототип; истинная целевая метка ему не выдаётся.',
        'Полный пул не означает, что T увидел каждый сегмент: из него детерминированно выбираются до 100 пар на тип конечного перехода. Полные validation-массивы используются для проверки readout; для T оценивается отдельная выборка пар. Повторение допустимых порядков не добавляет независимых сегментных пар.',
        r'\begin{table}[!ht]\centering\begin{tabular}{lrrr}\toprule',
        r'Задача & Train pairs & Validation pairs & Validation с порядками \\ \midrule']
    for row in pair_qa:
        paired=next(r for r in integrity['folds'] if r['experiment']==row['experiment'] and r['fold']=='validation')
        lines.append(f"{row['experiment']} & {row['train_pairs']} & {row['validation_pairs']} & {paired['pairs_including_orders']} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Размеры выборок T; уникальные пары и family coverage сохранены в pair integrity report.}\end{table}',
        r'\begin{table}[!ht]\centering\begin{tabular}{llrrrr}\toprule',
        r'Задача & Режим & Width & Параметры & MSE & Phoneme error \\ \midrule']
    )
    for row in aggregate:
        if row['model'] in conditions:
            lines.append(f"{row['experiment']} & {row['model'].replace('_',' ')} & {row['width']} & {row['parameters']} & {row['mse_mean']:.6f} & {100*row['phoneme_error_mean']:.1f}\\% "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Среднее трёх seeds, depth1. SD и полные per-endpoint метрики сохранены отдельно.}\end{table}',
        r'\begin{figure}[!ht]\centering\includegraphics[width=\linewidth]{figures/full_capacity.pdf}\caption{SD по seeds отражает вариативность обучения, не доверительный интервал популяции дикторов.}\end{figure}',
        r'\begin{figure}[!ht]\centering\includegraphics[width=\linewidth]{figures/full_intermediate.pdf}\caption{Промежуточная фонема в двухшаговых composition paths без teacher forcing.}\end{figure}',
        r'\subsection{Сильные controls и границы интерпретации}'])
    for row in posthoc['controls']:
        lines.append(f"{row['experiment']}: predicted-class symbolic prototype MSE {row['mse']:.6f}, phoneme error {100*row['phoneme_error']:.2f}\\%, пар {row['pairs']}, source families {row['families']}. Baseline добавлен на development-стадии; это не подтверждающее сравнение.")
    for experiment in experiments:
        best=min([r for r in aggregate if r['experiment']==experiment and r['model'] in ['fixed_path','variable_paths']],key=lambda r:r['mse_mean'])
        symbolic=next(r for r in posthoc['controls'] if r['experiment']==experiment)
        lines.append(f"Лучшая точечная средняя MSE условного MLP для {experiment}: {best['model'].replace('_',' ')} width{best['width']}, {best['parameters']} параметров, {best['mse_mean']:.6f}; отношение к symbolic baseline {best['mse_mean']/symbolic['mse']:.3f}. Выбор по MSE не заменяет ограничения по фонемной и промежуточной ошибке.")
        real=next(r for r in summary['metrics'] if r['experiment']==experiment and r['model']=='identity')['real_target_phoneme_error']
        lines.append(f"Readout ошибается на {100*real:.2f}\\% настоящих targets в парной выборке {experiment}. Это описание evaluator на этой выборке, не строгая нижняя граница ошибки синтетических предсказаний. Промежуточный classifier score также не исключает внераспределённых служебных векторов.")
    lines.append(r'\subsection{Контроль depth2}')
    lines.append('Для сравнения глубин сохранена отдельная matched-таблица с одним и тем же seed17, теми же парами, порядками и байтово совпадающими readout weights. Увеличение depth при фиксированном width меняет число параметров и compute; это не чистое сравнение архитектур при равной ёмкости. Среднее трёх depth1 seeds нельзя непосредственно противопоставлять единственному depth2 seed как оценку эффекта глубины.')
    for row in matched:
        if row['model']=='variable_paths' and row['width']==256:
            lines.append(f"{row['experiment']}, variable paths width256/seed17: depth1/2 MSE {row['depth1_mse']:.6f}/{row['depth2_mse']:.6f}, конечная фонемная ошибка {100*row['depth1_phoneme_error']:.1f}/{100*row['depth2_phoneme_error']:.1f}\\%, промежуточная {100*row['depth1_intermediate_phoneme_error']:.1f}/{100*row['depth2_intermediate_phoneme_error']:.1f}\\%. Разные метрики могут меняться в разных направлениях; одного seed недостаточно для устойчивого ранжирования.")
    lines.extend([r'\begin{table}[!ht]\centering\begin{tabular}{llrrrr}\toprule',
        r'Задача & Режим & Width & Параметры & MSE & Phoneme error \\ \midrule'])
    for row in depth['metrics']:
        if row['model'] in ['fixed_path','variable_paths']:
            lines.append(f"{row['experiment']} & {row['model'].replace('_',' ')} & {row['width']} & {row['parameters']} & {row['mse']:.6f} & {100*row['phoneme_error']:.1f}\\% "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Depth2, один seed17; бюджет 1500 updates.}\end{table}',
        r'\subsection{Может ли произвольно большая сеть решить эти пары идеально?}',
        r'В наблюдательном pairing один и тот же исходный сегмент и одна последовательность действий иногда получают разные target-произнесения. Детерминированная сеть не может дать два разных точных ответа на один вход. Для групп одинаковых входов $g$ неограниченный lookup oracle минимизирует MSE в среднем цели $\bar y_g$; эмпирическая нижняя граница равна $\sum_i w_i\|y_i-\bar y_{g(i)}\|^2/(d\sum_iw_i)$. Для variable paths вес пары распределяется поровну между допустимыми порядками. Это нижняя граница только для данного train objective; не популяционный noise floor и не граница validation.',
        r'\begin{table}[!ht]\centering\begin{tabular}{llrr}\toprule',
        r'Задача & Условие & Группы с конфликтом целей & Train lookup floor \\ \midrule'])
    for row in collision['rows']:
        lines.append(f"{row['experiment']} & {row['condition'].replace('_',' ')} & {row['groups_with_nonzero_target_variance']} & {row['empirical_lookup_mse_floor']:.8f} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Точные повторения входных сегментов; разные ID с одинаковыми векторами дополнительно не объединялись.}\end{table}',
        'Общий пошаговый T может иметь более высокую минимальную ошибку, чем неограниченный lookup. Положительная граница не доказывает недостаточную информацию encoder: источнику не выдана индивидуальная реализация независимого target-аудио. Для тезиса об идеальном предсказании требуется определённый детерминированный эталон или сравнение условных распределений, а не просто увеличение числа параметров.',
        'Один validation-диктор и повторяющиеся source/target families не дают популяционной оценки по людям. При pairing разных семей ошибки имеют перекрёстную зависимость по обоим концам; простой bootstrap только source-family не использовался. SD трёх seeds не подменяет эту неопределённость. Все сравнения остаются development, без принятия C1--C4.',
        r'Минимальная достаточная сеть не объявляется: численные допуски по конечным/промежуточным ошибкам и выигрышам ещё не зафиксированы, а символический control является обязательным конкурентом. Перед final test нужно выбрать проверяемое семейство и критерий по validation, зарегистрировать пороги и мощность. Источники таблиц --- отдельные runs/2026-11-18\_full-development-capacity и runs/2026-11-18\_full-depth-control.'])
    (ROOT/'paper/sections/full_training.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('Rendered',summary['fits'],'full-development fits and',depth['fits'],'depth controls.')


if __name__=='__main__':main()
