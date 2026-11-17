# Контроль глубины на полном development-пуле

Завершены восемь CUDA fits: application/composition × fixed/variable paths × widths64/256, depth2, seed17. Batch256, 1500 updates Adam lr0.001, terminal MSE, clip1. Пул, pairing и бюджет updates совпадают с основной depth1 серией. Замороженный readout обучен по тому же train-only протоколу (3000 updates, seed17); его SHA256/метрики сохранены отдельно.

Pair integrity report заново проверяет source/target, split и все конечные/промежуточные классы и сравнивает фактические пары и порядки с основной серией: массивы совпадают. Source/target — разные WAV и families при одном дикторе; train/validation дикторы и families не пересекаются. Final test не загружен. Это наблюдательные пары, не интервенции.

## Результат

Depth2/width256 содержит 405 504 параметра против 273 920 при depth1. Для variable paths с seed17 application MSE0.00130857 (depth1:0.00131548), composition0.00173942 (depth1:0.00173151). Увеличение глубины не дало единообразного улучшения на этих двух задачах. Одного seed и одной пары глубин недостаточно для статистического вывода; изменение глубины также изменяет параметры и compute, поэтому это не сравнение при фиксированной ёмкости.

Все конечные и промежуточные метрики, learning curves, per-endpoint диагностики и повторная загрузка checkpoint сохраняются в tables/results. В общую статью и SVG/PDF сравнение переносится вместе с основной серией. Численные validation-допуски для минимальной сети не зафиксированы; H4/C1–C4 не подтверждаются, H5 отложена.

## Повторение

Массивы: local-data/corpres-b1-individual-arrays; модели: local-data/full-development-models-d2. Полные хеши массивов/пар/weights/predictions и GPU/driver — рядом с config/environment/manifest. Источники **до обучения** и исходный Git commit автоматически сохранены в execution_code.json и reproduce/source; последующее добавление отчётов их не подменяет. Анализатор сохранён отдельно как reproduce/executed_analyze_strict_pilot.py. Повторять с новыми run/model directory, тем же внешним dataset и закрытым final test.
