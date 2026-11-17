# Полноразмерный development-пул: ёмкость общего оператора

Завершены 72 CUDA fits: application/composition × no-action/fixed-path/variable-path/action-only × widths64/128/256 × seeds17/42/2026. Depth1, общий T для всех шагов, batch256, 1500 updates Adam lr0.001, gradient clip1; loss только конечный MSE, без teacher forcing и intermediate supervision. Число объявленных параметров одинаково между режимами при одинаковой ширине: no-action зануляет action-code, сохраняя ту же архитектуру.

## Данные и контроль доступа

Пул: 638 851 train и 22 604 validation индивидуальных сегмента из полного проверенного B1-кэша. На каждый тип конечного перехода выбираются до 100 фиксированных пар: application22 600 train / 1400 validation; composition14 000 / 4200. После разворачивания допустимых validation-порядков composition содержит 6200 примеров, но только 4186 уникальных сегментных пар. Пул целиком доступен для sampling; T не обучается на каждом сегменте корпуса.

Source/target — один диктор, разные WAV и exact-text/metadata-MD5 семьи. Train/validation дикторы и семьи не пересекаются. Pair integrity report заново проверяет каждый индекс, split, конечный и промежуточный класс символического пути. Неподдержанных конечных переходов в этой серии нет. Final test не загружен. Пары остаются наблюдательными и не являются физическими вмешательствами.

Новый readout256–128–42 обучен только на train, 3000 updates, затем заморожен: accuracy91,95%, macro90,69% на реальных validation-сегментах. Это **не** лучший classifier магистерской; его исходные веса пока недоступны.

## Результат

Для width256/depth1 (273 920 параметров), средние трёх seeds:

| Validation | Режим | MSE | Конечная фонемная ошибка | Промежуточная ошибка |
|---|---|---:|---:|---:|
| Application | fixed | 0.00139625 | 17.10% | 18.19% |
| Application | variable | 0.00134597 | 17.45% | 17.81% |
| Composition | fixed | 0.00197820 | 20.95% | 15.32% |
| Composition | variable | 0.00172595 | 18.05% | 10.91% |

Вариация путей улучшает точечные composition-метрики; её меньший application MSE не сопровождается меньшей конечной фонемной ошибкой. Все ширины, seeds, learning curves и per-endpoint диагностики сохраняются; окончательное сравнение с сильным predicted-class symbolic prototype и результаты повторной загрузки находятся в results/posthoc_controls.json. Это development-сравнение, не подтверждающий тест.

Повторная загрузка и SHA256 всех 72 checkpoints проверены; все 216 проверок MSE/конечной/промежуточной ошибки совпали в заданных численных допусках. Predicted-class symbolic prototype остаётся сильнее: application MSE0.00113545 / phoneme error7.57%; composition MSE0.00148322 / error9.05%. Его истинная целевая метка не известна. Низкий MSE MLP без победы над этим control не подтверждает сложный механизм преобразований.

Аудит точных train-input collisions обнаружил разные targets у одного source+action sequence. Для variable composition есть 312 групп с ненулевой дисперсией целей; эмпирический lookup floor MSE0.00001845. Поэтому произвольно большая детерминированная сеть не решит все эти пары с нулевым loss. Это конечновыборочная граница для train objective, не популяционный noise floor или предел validation. Фиксированный общий T может иметь более высокий минимум. Разные произнесения без согласованного индивидуального target-шумового состояния не дают эталона «идеального предсказания».

Минимальный достаточный размер не установлен: заранее численно зафиксированных допусков ещё нет; сильные class/prototype controls обязательны. Один validation-диктор, повторяющиеся источники и цели образуют перекрёстную зависимость. SD seeds характеризует обучение; простой bootstrap только по source-family для таких пар не использован. C1–C4/H4 не принимаются, H5 отложена.

## Воспроизведение

Внешние массивы: local-data/corpres-b1-individual-arrays; checkpoints: local-data/full-development-models-d1. SHA256 моделей/массивов/пар/predictions сохранены в manifests. Точные численные параметры — config.json; среда, GPU/driver и команды — рядом. Тяжёлые данные/weights не включены в Git, итоговые CSV/JSON и SVG/PDF включены.

Первоначальный trainer сохранён в reproduce/executed_train_strict_pilot.py и совпадает по логике с Git fbbcd2b. После начала этой серии в основной trainer добавлен автоматический снимок кода на старте; численная схема обучения не менялась. Для точного replay entrypoint использовать сохранённый файл как scripts/train_strict_pilot.py в отдельной копии проекта с остальными snapshot-исходниками. Registration snapshot и diff отдельно фиксируют состояние последующего анализа; отдельный executed_analyze_strict_pilot.py сохраняет использованный анализатор. Запускать с новыми run/model directory и полным внешним dataset. Final test оставлять закрытым.
