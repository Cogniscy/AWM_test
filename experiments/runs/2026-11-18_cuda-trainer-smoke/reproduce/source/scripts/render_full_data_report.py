"""Render verified full extraction and sealed-test array preparation into the draft."""
import json
from research_common import ROOT


def main():
    audit=json.loads((ROOT/'experiments/runs/2026-11-18_full-b1-integrity/results/summary.json').read_text(encoding='utf-8'))
    arrays=json.loads((ROOT/'experiments/runs/2026-11-18_full-individual-arrays/results/summary.json').read_text(encoding='utf-8'))
    assert audit['all_verified'] and audit['expected']==audit['verified']
    assert not arrays['final_test_embeddings_loaded']
    lines=[r'\section{Завершённое полноразмерное извлечение B1}',
        fr"Проверены все {audit['verified']:,} записи принятого sample-aligned inventory ({audit['audio_hours']:.4f} часа): {audit['frames']:,} фреймов и {audit['pooled_segments']:,} индивидуальных сегментных средних. Для каждой записи заново сверены SHA256 входных WAV/B1, NPZ, структура и конечность массивов; отдельно сохранены хеши JSON-метаданных. Повреждений и пропусков нет. Источники чисел --- runs/2026-11-17\_full-b1-extraction и runs/2026-11-18\_full-b1-integrity.",
        f"Из {audit['segments']:,} B1-интервалов исключены {audit['exclusion_counts']['empty_label']:,} с пустой меткой и {audit['exclusion_counts']['no_frame_center']:,} без центра фрейма. Эти исключения не заменяются нулевыми векторами. Сырые метки сохранены; весь набор ещё не равен broad 42-class поднабору для обучения.",
        'Протокол использует полный контекст произнесения, замороженный публичный HuBERT-Soft v0.1, mono resampling до 16 кГц и center pooling. Последний запуск переиспользовал 2122 готовые записи и вычислил 34717. Его wall time около 3874 с; сумма сохранённого encoder time по всем записям около 2539 с, а интервал создания шардов, включая паузы, около 4280 с. Эти величины описывают разные процессы и не образуют стандартизованный speed benchmark. Максимум CUDA allocated memory 1,67 ГиБ; чанкинг не применялся.',
        r'\subsection{Массивы для независимых development folds}',
        r'После аудита подготовлены L2-нормированные средние отдельных сегментов, label/speaker/utterance/segment IDs и соседние классы. Применены зафиксированные ранее speaker и exact-text/metadata-MD5 family folds; пересечения дикторов и семей между train/validation равны нулю. Хеши массивов и индекс внешних данных сохранены в runs/2026-11-18\_full-individual-arrays.',
        r'\begin{table}[!ht]\centering\begin{tabular}{lrr}\toprule',
        r'Fold & WAV & Индивидуальные сегменты \\ \midrule']
    for fold in ['train','validation']:
        row=arrays['folds'][fold]
        lines.append(f"{fold} & {row['utterances']} & {row['segments']} "+chr(92)*2)
    lines.extend([r'\bottomrule\end{tabular}\caption{Broad 42-class выборка; final test не загружен.}\end{table}',
        'Целостность кэша не является экспертной проверкой акустической точности всех границ. Inventory исключает 40 структурных случаев и отдельно 325 файлов с межотсчётными байтовыми границами; последние не объявляются ошибками аннотации. Exact-family split не исключает все близкие тексты. Один validation-диктор ограничивает выводы о переносе между людьми.',
        'Final-test embeddings физически извлечены и проверены только на целостность. Их сегменты не загружались в train/validation массивы и не использовались для выбора модели или расчёта качества. Выбор source/target из разных WAV и текстовых семей устраняет прямое совпадение аудиоконтекста, но такие пары остаются наблюдательными и не становятся интервенционными контрфактуалами.'])
    (ROOT/'paper/sections/full_extraction.tex').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('Rendered verified full extraction and train/validation folds.')


if __name__=='__main__':main()
