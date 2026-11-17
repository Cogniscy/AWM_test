"""Generate vector figures, tables and manuscript from completed follow-up stages."""
import collections
import csv
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_common import ROOT,save_json


def save_figure(fig,directory,name,paper_name):
    directory.mkdir(exist_ok=True)
    for suffix in ['svg','pdf']:
        metadata={'Date':None} if suffix=='svg' else {'CreationDate':None,'ModDate':None}
        fig.savefig(directory/(name+'.'+suffix),metadata=metadata)
        shutil.copy2(directory/(name+'.'+suffix),ROOT/'paper/figures'/(paper_name+'.'+suffix))
    plt.close(fig)


def main():
    plt.rcParams.update({'svg.hashsalt':'AWM-followup-20261117','svg.fonttype':'none','pdf.fonttype':42})
    run=ROOT/'experiments/runs/2026-11-17_strict-predictor-pilot'
    summary=json.loads((run/'results/summary.json').read_text())
    post=json.loads((run/'results/posthoc_controls.json').read_text())
    readout=json.loads((run/'results/readout.json').read_text())
    groups=collections.defaultdict(list)
    for row in summary['metrics']:groups[(row['experiment'],row['model'],row['width'])].append(row)
    aggregate=[]
    for (experiment,model,width),rows in sorted(groups.items()):
        aggregate.append({'experiment':experiment,'model':model,'width':width,'parameters':rows[0]['parameters'],
            'seeds':len(rows),'mse_mean':float(np.mean([r['mse'] for r in rows])),
            'mse_sd':float(np.std([r['mse'] for r in rows],ddof=1)) if len(rows)>1 else 0.,
            'phoneme_error_mean':float(np.mean([r['phoneme_error'] for r in rows])),
            'phoneme_error_sd':float(np.std([r['phoneme_error'] for r in rows],ddof=1)) if len(rows)>1 else 0.})
    with (run/'tables/aggregate.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(aggregate[0]));writer.writeheader();writer.writerows(aggregate)
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for col,experiment in enumerate(['application','composition']):
        control=next(r for r in post['controls'] if r['experiment']==experiment)
        for condition in ['no_action','fixed_path','variable_paths','action_only']:
            rows=[r for r in aggregate if r['experiment']==experiment and r['model']==condition]
            for i,key in enumerate(['mse','phoneme_error']):
                axes[i,col].errorbar([r['parameters'] for r in rows],[r[key+'_mean'] for r in rows],
                    yerr=[r[key+'_sd'] for r in rows],marker='o',capsize=2,label=condition)
        for i,key in enumerate(['mse','phoneme_error']):
            axes[i,col].axhline(control[key],color='black',ls='--',label='predicted-class symbolic')
            axes[i,col].set(xlabel='Parameters',ylabel='Validation '+key,title=experiment+' holdout');axes[i,col].grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    save_figure(fig,run/'figures','validation_capacity','strict_validation_capacity')
    vtl=ROOT/'experiments/runs/2026-11-17_vtl-repeatability'
    sensitivity=json.loads((vtl/'results/summary.json').read_text())
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
    for i,action in enumerate(['LP','TCY','LP+TCY']):
        values=[r['mean_embedding_mse'] for r in sensitivity['effects'] if r['action']==action]
        ax.bar(np.arange(3)+(i-1)*.24,values,width=.24,label=action)
    ax.axhline(sensitivity['repeat_embedding_mse_mean'],ls='--',color='black',label='within-state repeat MSE (mean)')
    ax.axhline(sensitivity['repeat_embedding_mse_max'],ls=':',color='gray',label='within-state repeat MSE (max)')
    ax.set(xticks=np.arange(3),xticklabels=['a','i','u'],yscale='log',ylabel='Embedding MSE',title='Simulator pilot: 3 repetitions per geometric state')
    ax.legend(fontsize=7)
    save_figure(fig,vtl/'figures','sensitivity','vtl_sensitivity')
    lines=[r'\section{Пилот на отдельных произнесениях и новые контроли}',
        'Выделены 500 train-записей пяти дикторов и 100 validation-записей Mikhail из непересекающихся текстовых семейств. Получены 15\\,497 train и 4\\,711 validation сегментов broad-поднабора. Прототипы не используются как обучающие примеры предиктора. Все embeddings заморожены; каждый сегмент нормируется L2.',
        f"Новый readout 256--128--42 обучен только на train и затем заморожен; validation accuracy {100*readout['validation_accuracy']:.2f}\\%, macro accuracy {100*readout['macro_accuracy']:.2f}\\%. Это другой словарь и протокол, поэтому числа не сравниваются напрямую с classifier магистерской.",
        'Выполнены 48 CPU-прогонов: два независимых эксперимента application/composition holdout, четыре режима (включая action-only), две ширины и три seeds. Shared predictor имеет один residual-блок; 300 обновлений Adam, batch 256, learning rate 0.001, terminal MSE. Final test не открывался. Модель выбирается не по этим числам: это development pilot, численные пороги минимальности ещё не зафиксированы.',
        r'\begin{table}[!ht]\centering\begin{tabular}{llrr}\toprule',
        r'Тест & Модель (ширина 64) & MSE & Ошибка фонем \\ \midrule']
    for experiment in ['application','composition']:
        for model in ['fixed_path','variable_paths','action_only']:
            row=next(r for r in aggregate if r['experiment']==experiment and r['model']==model and r['width']==64)
            lines.append(f"{experiment} & {model.replace('_',' ')} & {row['mse_mean']:.6f} & {row['phoneme_error_mean']:.3f} "+chr(92)*2)
        c=next(r for r in post['controls'] if r['experiment']==experiment)
        lines.append(f"{experiment} & predicted-class symbolic & {c['mse']:.6f} & {c['phoneme_error']:.3f} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Development-результаты; для MLP среднее трёх seeds.}\end{table}',
        r'\begin{figure}[!ht]\centering\includegraphics[width=\linewidth]{figures/strict_validation_capacity.pdf}\caption{Среднее и SD по seeds; интервалы характеризуют обучение, не популяцию дикторов.}\end{figure}',
        'Символический контроль с распознанным исходным классом сильнее исследованных MLP по MSE. Action-only иногда уменьшает MSE, но имеет существенно большую фонемную ошибку: один критерий регрессии недостаточен. Ошибка readout на настоящих targets составляет около 13.2\\% для application и 10.1\\% для composition; это диагностический уровень, а не математическая нижняя граница ошибки на предсказанных векторах.',
        'Оценки checkpoint после повторной загрузки воспроизведены для всех 48 моделей. Application validation содержит 36 исходных произнесений, composition --- 85; неподдержанные пары концов отмечены отдельно. Исследовательский bootstrap по семействам условен на одном validation-дикторе и не является одновременным подтверждающим интервалом C1--C4.',
        'Первый pilot использует source и target из одного произнесения. Поскольку encoder контекстный, source-представление может иметь доступ к target-аудио через Transformer; это существенное ограничение интерпретации. Добавлен posthoc-контроль с target того же класса и диктора из другого WAV и другого текстового семейства. Отдельный контроль обучения на раздельных WAV рассматривается следующим этапом. Наблюдательные пары в любом случае не становятся физическими контрфактическими парами.',
        r'\section{Первый интервенционный генератор: feasibility}',
        r'Использован официальный VocalTractLab 2.4 и анатомический файл JD2.speaker \cite{birkholz2025vtlmanual}. Синтезированы 12 геометрических состояний на основах a/i/u, затем отдельная серия из 36 примеров с тремя повторами каждого состояния. LP и TCY --- геометрические параметры; их соответствие фонологическим действиям не предполагается автоматически. Tube geometry, запросы управления и SHA256 DLL/speaker сохранены.',
        f"Повтор одного геометрического состояния не дал идентичный waveform: максимальная разница {sensitivity['repeat_wave_max_difference']:.4f}; средний within-state embedding MSE {sensitivity['repeat_embedding_mse_mean']:.3g}, максимум {sensitivity['repeat_embedding_mse_max']:.3g}. API reset не обеспечивает проверенного общего случайного шума. Будущий H4 должен использовать повторные реализации/распределения либо отдельно реализованную фиксацию шума.",
        r'\begin{figure}[!ht]\centering\includegraphics[width=\linewidth]{figures/vtl_sensitivity.pdf}\caption{Изменения mean embedding и вариативность повторов; описательный pilot, не тест значимости эффектов.}\end{figure}',
        'Эффект небольшого изменения LP в HuBERT-Soft сопоставим с вариативностью повторов; TCY для i/u заметно изменяет представление. Это не доказывает отсутствие LP-информации: проверены лишь три основы и три повтора. Но измерительная чувствительность должна быть проверена до критерия причинного предсказания. H4 не считается выполненной; H5 отложена.',
        r'Широкая таблица русских соответствий использует IPA/SAMPA источник \cite{russiansampa2008}; он не заменяет codebook редких меток CORPRES или измерение артикуляции.'])
    (ROOT/'paper/sections/followup_pilots.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    save_json(run/'results/aggregate.json',aggregate)
    print('Rendered strict-pilot and VTL figures and manuscript section.')


if __name__=='__main__':main()
