"""Produce retained descriptive pilot analysis and vector figures; no inference."""
import csv
import argparse
import json
import shutil
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_common import ROOT,save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=__import__('pathlib').Path,default=ROOT/'experiments/runs/2026-11-17_predictor-development-pilot')
    args=parser.parse_args()
    run=args.run
    summary=json.loads((run/'results/summary.json').read_text())
    groups=defaultdict(list)
    for row in summary['results']:groups[(row['condition'],row['width'])].append(row)
    aggregates=[]
    for (condition,width),rows in sorted(groups.items()):
        values=[r['development_mse_all_paths'] for r in rows]
        aggregates.append({'condition':condition,'width':width,'parameters':rows[0]['parameters'],
            'seeds':len(rows),'mean_mse':float(np.mean(values)),'sd_over_seeds':float(np.std(values,ddof=1)),
            'min_mse':min(values),'max_mse':max(values)})
    save_json(run/'results/analysis.json',{'aggregates':aggregates,
        'identity_mse':summary['results'][0]['identity_mse'],
        'symbolic_oracle_mse':summary['results'][0]['symbolic_oracle_train_prototype_mse'],
        'uncertainty':'SD across three seeds is descriptive training variability; no population CI or confirmatory test.'})
    with (run/'tables/aggregate.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(aggregates[0]));writer.writeheader();writer.writerows(aggregates)
    plt.rcParams.update({'svg.hashsalt':'awm-development-20261117','svg.fonttype':'none','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
    for condition in ['no_action','fixed_path','variable_paths']:
        selected=[r for r in aggregates if r['condition']==condition]
        ax.errorbar([r['parameters'] for r in selected],[r['mean_mse'] for r in selected],
            yerr=[r['sd_over_seeds'] for r in selected],marker='o',capsize=3,label=condition)
    ax.axhline(summary['results'][0]['identity_mse'],ls='--',color='gray',label='identity')
    ax.axhline(summary['results'][0]['symbolic_oracle_train_prototype_mse'],ls=':',color='black',label='symbolic oracle prototype')
    ax.set(xlabel='Parameters',ylabel='Development prototype MSE',title='Engineering pilot: mean and SD over 3 seeds')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    figures=run/'figures';figures.mkdir(exist_ok=True)
    fig.savefig(figures/'capacity.svg',metadata={'Date':None})
    fig.savefig(figures/'capacity.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    for suffix in ['svg','pdf']:shutil.copy2(figures/f'capacity.{suffix}',ROOT/f'paper/figures/development_capacity.{suffix}')
    extraction=json.loads((ROOT/'experiments/runs/2026-11-17_b1-extraction-pilot-v2/results/summary.json').read_text())
    preflight=json.loads((ROOT/'experiments/runs/2026-11-17_encoder-preflight/results/summary.json').read_text())
    lines=[r'\section{Выполненные этапы: технический пилот 17 ноября}',
        r'\subsection{Encoder и извлечение}',
        'Проверены замороженный HuBERT-Soft и CUDA inference на RTX 3070 Ti. Полный SHA256 checkpoint сохранён в записи P0. На контрольном примере после L2-нормировки максимальная абсолютная ошибка составляет '+f"{preflight['l2_normalized_max_absolute_error']:.6g}"+r'; точная идентичность историческому прогону не установлена. Веса прежних classifier отсутствуют.',
        f"В B1 pilot обработано {extraction['utterances']} записей пяти обучающих дикторов, {extraction['audio_seconds']:.2f} секунды аудио. Получено {extraction['frames']} фреймов и {extraction['pooled_segments']} средних сегментов. Непустых сегментов без центра фрейма: {extraction['no_frame_center']}; пустых меток: {extraction['empty_labels']}.",
        f"Encoder inference занял {extraction['inference_seconds']:.3f} секунды; пиковая выделенная CUDA-память --- {extraction['cuda_peak_allocated_bytes']/2**20:.1f} МиБ. Линейная оценка полного inference --- {extraction['full_54h_inference_seconds_linear_estimate']/60:.1f} минуты, без I/O и поправки на длинные записи. Завершённый кэш прошёл проверку хешей; возобновление прерванного extraction пока не реализовано.",
        r'\subsection{Техническое обучение}',
        'Выполнены 18 CPU-прогонов: ширины 16 и 64, три режима условия и seeds 17, 42, 2026. Общий оператор применялся дважды; 200 обновлений Adam с learning rate 0.003 и terminal MSE. Использован предварительный граф, 80 произнесений для train-прототипов и 20 для development-прототипов. Семейства текстов не проверены; новые применения и композиции не отложены. Это диагностика реализации, не подтверждающий эксперимент.',
        r'\begin{table}[!ht]\centering\begin{tabular}{lrrr}\toprule',
        r'Режим & Ширина & Параметры & MSE (среднее) \\\midrule']
    for row in aggregates:
        name=row['condition'].replace('_',' ')
        lines.append(f"{name} & {row['width']} & {row['parameters']} & {row['mean_mse']:.6f} " + chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Development-оценка на прототипах; три seed, не популяционная оценка.}\end{table}',
        r'\begin{figure}[!ht]\centering\includegraphics[width=\linewidth]{figures/development_capacity.pdf}\caption{Технический pilot: среднее и стандартное отклонение по seeds.}\end{figure}',
        f"Identity MSE: {summary['results'][0]['identity_mse']:.6f}; oracle символического класса с train-прототипом: {summary['results'][0]['symbolic_oracle_train_prototype_mse']:.6f}. Последний использует истинный исходный класс и является диагностикой, а не равноинформированным classifier baseline.",
        r'Результаты не устанавливают минимальную достаточную ёмкость, причинность или перенос на неизвестные композиции. Следующий этап требует проверки IPA/действий, независимых split, обучения на индивидуальных произнесениях и закрытых тестов. H4 требует отдельного интервенционного набора.'])
    (ROOT/'paper/sections/stage_reports.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(aggregates,indent=2))


if __name__=='__main__':main()
