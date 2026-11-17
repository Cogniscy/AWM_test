# P2: пилот B1 extraction

100 записей длительностью 1–6 секунд: по 20 от Alexander, Galina, Maria, Petr, Vladimir. Mikhail и Victoria из кандидатного validation/test split не использованы. Отбор seed 17 по индексу аудита, исключены B1 structural issues. Архивные части проверены по полным SHA256; извлечены только выбранные WAV/B1, части не склеивались.

Получено 15170 фреймов и 2524 средних embedding из 2680 интервалов. 151 пустая метка пропущена; пять непустых сегментов не содержат центра фрейма. Embeddings raw float32, full-utterance context, 16 кГц, B1 center pooling; downstream pilot нормирует каждый сегмент L2 перед построением прототипов.

Время encoder около 4,91 секунды на 304,35 секунды аудио; точные значения в results/summary.json. Пиковая выделенная CUDA-память около 482 МиБ, это не полный расход VRAM процесса. Линейная оценка inference всего корпуса около 53 минут, без I/O, загрузки модели и дополнительной стоимости длинных записей. Это ориентир, не измеренный полный прогон. Frame float32-кэш оценён примерно в 10 ГБ без накладных расходов.

Повторение: `python scripts/run_extraction_pilot.py prepare --output local-data/b1-pilot --index <corpres_index.sqlite> --parts <parts-dir>`, затем `python scripts/run_extraction_pilot.py extract --output local-data/b1-pilot --run <fresh-run-dir>`. Использовать GPU-окружение requirements-gpu.txt и checkpoint из P0. Для новой машины индекс регенерируется скриптами полного аудита. Selection и prepared hashes сохранены; большие WAV/NPZ остаются внешними.

Завершённый кэш проверяется через ту же extract команду с --resume. Это проверка reuse с SHA256; продолжение частично завершённого extraction ещё не реализовано. Полный P3 остаётся закрыт до такого resume, полной проверки alignment, IPA/split и стоимости длинных записей. Проверка границ здесь структурная, не акустическая экспертная.
