"""Render exact reported diagnostics and explicit assumptions into the extended draft."""
import json
from research_common import ROOT


def main():
    seed=json.loads((ROOT/'experiments/runs/2026-11-17_vtl-seed-control/results/summary.json').read_text())
    bound=json.loads((ROOT/'experiments/runs/2026-11-17_output-rank-diagnostic/results/summary.json').read_text())
    control=json.loads((ROOT/'experiments/runs/2026-11-17_disjoint-context-control-v2/results/summary.json').read_text())
    lines=[r'\section{Дополнительные проверки интерпретации}',
        r'\subsection{Исключение прямого пересечения source и target аудио}',
        'Отдельный development-контроль обучает предиктор на source/target из разных WAV и разных текстовых семейств при одном дикторе и нужных классах. Сохранены train/validation speaker/text folds; final test закрыт. Выполнено восемь fits, ширина 64, seed 17, 600 updates. Этот бюджет отличается от исходных 300 updates, поэтому различие метрик не приписывается одному только pairing.',
        r'\begin{table}[!ht]\centering\begin{tabular}{llrr}\toprule',
        r'Тест & Режим & MSE & Ошибка фонем \\ \midrule']
    for row in control['metrics']:
        if row['model'] in ['fixed_path','variable_paths','action_only']:
            lines.append(f"{row['experiment']} & {row['model'].replace('_',' ')} & {row['mse']:.6f} & {row['phoneme_error']:.3f} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Раздельные WAV: development, один seed.}\end{table}',
        'Результат не требует прямого наличия target waveform в source-контексте, однако наблюдательная пара всё ещё не является контрфактической. Теперь исходные и целевые семейства образуют перекрёстную зависимость; простой bootstrap только по source family не применяется. Нужен отдельный многокластерный/блочный дизайн для подтверждающих интервалов.',
        r'\subsection{Проверенное управление вариативностью VTL}',
        'В исходниках официального пакета обнаружены два механизма: TdsModel reset фиксирует mt19937 seed 10, а GeometricGlottis2025 использует C rand для jitter. Для конкретной Windows DLL проверен экспериментальный hook ucrtbase srand перед официальным reset; это не штатный переносимый API setter.',
        f"Во всех {seed['comparisons']} проверенных сочетаниях состояния и seed два повтора совпали точно: max abs {seed['max_difference']:.1f}. При смене seed waveform изменяется, max abs {seed['different_seed_wave_max_difference']:.6f}. Сохранены SHA256 VTL DLL, JD2 и ucrtbase. Таким образом, для проверенной сборки получен эмпирически воспроизводимый механизм общего шума; перенос на другие binaries требует новой проверки.",
        'Этот результат уточняет предыдущую отрицательную проверку reset-only, не отменяя её. Он позволяет строить пары G(q,u) и G(I(q),u) в ограниченном мире генератора. Сам по себе seed hook не обучает предиктор, не доказывает независимость геометрических параметров и не подтверждает C1--C4.',
        r'\subsection{Нижняя граница, обусловленная выходным bottleneck}',
        r'Для реализованного shared residual оператора $z_{t+1}=z_t+Wh_t+b$ при фиксированной длине $K$ имеем $\widehat\Delta=\hat z_K-z_0=W\sum_t h_t+Kb$. После центрирования по примерам матрица предсказанных смещений имеет ранг не выше ширины выходного bottleneck $w$. Поэтому при сингулярных значениях $s_j$ центрированной матрицы истинных смещений необходимая граница равна',
        r'\begin{equation}\mathrm{MSE}\geq \frac{1}{Nd}\sum_{j>w}s_j^2.\end{equation}',
        'Условия: общий выходной W на всех шагах, исходный source сохраняется в residual skip, длина одинакова и после residual addition нет нормировки или другой нелинейности. Action-only с обнулённым исходным source этой границей относительно настоящего source не покрывается.',
        r'\begin{table}[!ht]\centering\begin{tabular}{lrr}\toprule',
        r'Validation & Граница для w=16 & Граница для w=64 \\ \midrule'])
    for name,item in bound['experiments'].items():
        values={r['width']:r['oracle_mse_lower_bound'] for r in item['lower_bounds']}
        lines.append(f"{name} & {values[16]:.6g} & {values[64]:.6g} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Oracle rank-диагностика наблюдаемых смещений, не обученный baseline.}\end{table}',
        'PCA здесь использует validation targets лишь для описания необходимой геометрической границы; её базис не используется предиктором. Граница не обещает, что функция от source и действия может её достичь. Наблюдаемый MLP существенно выше неё, поэтому одними ограничениями выходного ранга слабый pilot не объясняется. Малый размер нельзя интерпретировать как доказательство причинной структуры.',
        r'Для $C$ прототипов любые разности лежат в $\operatorname{span}\{p_c-p_1\}$ размерности не выше $C-1$, независимо от устройства encoder. Поэтому низкий ранг переходов между 42 центрами сам по себе тривиален; индивидуальные произнесения, символический контроль и независимые вмешательства существенно усиливают проверку.'])
    (ROOT/'paper/sections/additional_diagnostics.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('Rendered disjoint-context, seed-control and output-rank diagnostics.')


if __name__=='__main__':main()
