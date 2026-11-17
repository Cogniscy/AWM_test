# Атомарные операторы, обученные только на составных endpoints

Completed: 24 CPU fits, widths16/64, no-action/fixed/variable/action-only, seeds17/42/2026. 1000 full-batch updates Adam lr0.001; общий residual T depth1, terminal MSE. Train: 12 независимых геометрических основ, 24 anchor-состояния (две реализации шума), 72 endpoint-пары AB/AC/BC. Training_access.json доказывает отсутствие атомарных/промежуточных targets среди использованных для fitting T.

Validation: четыре новые основы и новый noise seed2026. Истинные G(q,u)/G(I(q),u) взяты из coupled-noise набора, проверенного повторным синтезом всех 224 сигналов в перемешанном порядке. Проверены скрытые атомарные A/B/C, знакомые пары на новых основах и ABC/шесть порядков. True intermediate не подаётся в rollout. Final test отсутствует; seeds/перестановки не превращают четыре основы в большую независимую выборку.

## Результат

Width64, средние по трём seeds: atomic MSE fixed0.000955/variable0.000861, identity0.001162; ABC fixed0.004259/variable0.003081, no-action0.002314. Низкий train endpoint loss не обеспечивает правильную факторизацию или перенос на ABC. ABC одновременно новая длина и новый состав; validation меняет и основу, и seed, поэтому отдельная причина ошибки не изолирована. Пооперационные атомарные метрики сохранены отдельно, чтобы большой эффект TCY не скрывал LP.

Независимый ridge observer (λ0.01, train-only 000 и составные endpoints) оценивает requested LP/TCY/JA и измеренные waveform log RMS/centroid. Для нескольких полей real-target normalized RMSE хуже constant train mean; observer не прошёл самостоятельную валидацию. Его нельзя использовать как доказательство физической точности T. Это не доказательство отсутствия такой информации в encoder: проверен слабый линейный observer на малом наборе.

В results/criteria_status.json: H4_claim=false, H5_claim=false. C1–C4 не приняты. Домен — одна синтетическая анатомия и геометрические управления; успешное освоение этих действий также не переносилось бы автоматически на фонологические операции CORPRES. Для следующего этапа нужны независимые composition/length/noise оси, больше основ, валидированный observer и preregistration.

## Материалы

Полные метрики по основе/порядку, learning curves, aggregate, acoustic readout, графики SVG/PDF, конфиг и training log сохранены. Checkpoints внешние local-data/controlled-vtl-models-v2; SHA256 в models_manifest.json. Повторять в новом каталоге с commands.txt и соответствующим dataset/verification. Анализ не вычисляет подтверждающие интервалы по четырём основам.
