# Импорт исторической оценки classifier

Статус: imported. Источник — `src/phoneme_embeddings/classifier/recovery/` в commit `5d43bb2ce5be76ce788017d27b6f0c2ecc4a39dd`. Это не новый inference и не эксперимент обучения AWM predictor.

VACXUXVEXO: 42 класса, 163 224 подходящих кадра, accuracy 84,076%; RGCAIQYZHB: 46 классов, 179 089 кадров, accuracy 79,615%. Словари и поднаборы различаются. В исходных данных были только однородные тройки меток; общие basename между train/test не позволяют восстановить независимость по дикторам.

`results/metrics.json` хранит метрики и хеши исходных checkpoint и наборов. `results/*confusion.csv` позволяют проверить арифметику метрик без весов. На текущей машине пересчёт матриц совпал до 1e-12.

## Повторение

Для арифметической проверки из корня репозитория: `uv run --no-project --python 3.13 --with numpy==2.3.5 python scripts/repository_checks.py`.

Для полного исторического inference дополнительно получить точные checkpoint и train/test embeddings по SHA256 из metrics.json, восстановить исходные пути в `reproduce/evaluate.py` и использовать Python 3.12 + NumPy 2.3.5, как указано в исходном report.md. Архивирование исходников не означает доступность закрытого сетевого каталога. Старый скрипт требует адаптации путей; неизменённая копия сохранена для provenance.
