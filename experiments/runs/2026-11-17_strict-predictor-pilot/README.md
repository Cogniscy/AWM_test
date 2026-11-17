# Individual-segment pilot: новые применения и составы

Completed: 48 CPU fits, два эксперимента application/composition, четыре режима (no-action/fixed/variable/action-only), ширины 16/64, три seeds 17/42/2026. Shared residual predictor depth 1 применяется дважды; 300 обновлений Adam lr=0.001, batch 256, terminal MSE, последний update. Новые применения/составы validation не входят в train paths. Final test не открывался; минимальная достаточная сеть не выбрана.

Данные: 500 train WAV пяти дикторов и 100 validation WAV Mikhail, без общих exact-text/audio-MD5 families. Новый readout 256→128→42 обучен только на train (600 updates), затем заморожен и не участвует в loss предиктора. На настоящих validation-сегментах accuracy 89.66%, macro 87.03%. Это новый evaluator и другой словарь, не восстановленный classifier магистерской. Веса и SHA256 всех 48 моделей/readout сохранены внешне.

## Результат

Application width64 mean MSE: fixed 0.002100, variable 0.002077; composition: fixed 0.002953, variable 0.002915. Реальный predicted-class symbolic prototype control сильнее по MSE: 0.001242/0.001589. Он распознаёт исходный класс frozen readout, применяет известные действия и возвращает train-прототип; oracle использует истинный класс отдельно. При недопустимом символическом состоянии control возвращает исходный распознанный прототип; такие случаи подсчитаны.

Action-only иногда имеет меньший MSE, чем условный MLP, но намного большую фонемную ошибку. Поэтому MSE не является достаточным критерием. Ошибка evaluator на настоящих targets сообщается отдельно и не является строгой нижней границей ошибки на predictions. Выигрыш variable-path в этом pilot не является подтверждающим статистическим выводом.

## Покрытие и ограничения

Target/source первой серии находятся в одном WAV. Это сохраняет диктора и часть контекста, но контекстный Transformer source может видеть target-аудио: нельзя интерпретировать успех как прогноз ненаблюдаемого физического результата. Поэтому добавлен posthoc-контроль другого WAV/текстового семейства с тем же target-классом и отдельное обучение disjoint-context-control-v2. Для сравнения величин учитывать, что в новом контроле другой бюджет updates и один seed.

Application: 4480 train endpoint-примеров, 280 validation-примеров, 36 validation WAV; composition: 2780/820 endpoint-примеров (1220 оценочных порядков), 85 validation WAV. Неподдержанные endpoint-пары явно перечислены в pair_qa.json. Повторы по routes не считаются независимыми. Exploratory family-bootstrap интервал условен на одном validation-дикторе, не скорректирован как C1–C4 и не даёт популяционный вывод по дикторам. Близкие тексты могут оставаться зависимыми.

## Воспроизведение

Команды в commands.txt; exact исполненный исходный trainer сохранён в reproduce/executed_train_strict_pilot.py до расширения CLI. Source snapshot содержит остальной код; все 48 checkpoint-метрик независимо воспроизведены после загрузки. Массивы и predictions внешние local-data/b1-strict-arrays. Reproduction на новом checkout использует исходный trainer либо тот же within-utterance режим и новые каталоги outputs; готовые результаты не перезаписывать. Статистические controls, aggregate.csv, learning_curves.csv, SVG/PDF и модели SHA256 хранятся в этой записи.
