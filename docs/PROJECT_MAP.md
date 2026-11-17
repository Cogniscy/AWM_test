# Карта проекта

## Источники истины

| Вопрос | Где смотреть | Что там хранится |
|---|---|---|
| Что известно сейчас? | [Статус](../openspec/STATUS.md) | Факты, проверки, отсутствующие артефакты |
| Что делать дальше? | [Дорожная карта](../openspec/ROADMAP.md) | Последовательность этапов и критерии |
| Как получать embeddings и проводить серию? | [План исполнения](../experiments/plans/EXECUTION_PLAN.md) | Зависимости, пилоты, обучение, H4 и анализ |
| Каким должно быть поведение? | [OpenSpec specs](../openspec/specs/) | Действующие требования |
| Как развивается benchmark? | [Активное изменение](../openspec/changes/compositional-phoneme-benchmark/) | Proposal, design, specs и задачи с отдельными development/confirmatory статусами |
| Откуда взялось число? | [Индекс экспериментов](../experiments/INDEX.md) | Запись результата, таблицы, provenance |
| Где текст для публикации? | [Статья](../paper/README.md) | TeX, BibTeX, источники, анализ, текущий PDF |

## Код и компоненты

| Область | Основные файлы | Граница ответственности |
|---|---|---|
| Чтение и извлечение | `src/phoneme_embeddings/audio.py`, `segmentation.py`, `extract.py` | WAV → frozen embeddings → разметка |
| Новый B1-протокол | `audited_b1.py`, `b1_cache.py`, `scripts/extract_b1_dataset.py` | Геометрия центров, sample-aligned границы, атомарные внешние шарды и resume |
| Исследовательские массивы | `scripts/build_individual_arrays.py`, `audit_full_b1_cache.py` | Полная проверка SHA256 и train/validation без final test |
| Временная привязка | `alignment.py`, `encoders/*` | Интервалы фреймов и pooling |
| Продолжение | `resume.py`, `tests/test_resume.py` | Проверка сохранённых результатов |
| Старые classifier | `classifier/`, `classifier/training/` | Архитектуры, словари, оценка и исторические исходники |
| Действия и граф | `transition_graph.py`, `configs/corpres_*.json` | Допустимые рёбра и пути |
| Legacy UI predictor | `mlp_experiments.py` | Исходный одношаговый MLP над прототипами |
| Общий пошаговый predictor | `src/phoneme_embeddings/compositional.py`, `scripts/train_strict_pilot.py` | Настраиваемые width/depth, повторное применение T, terminal loss и intermediate diagnostics |
| Проверки predictor | `scripts/analyze_strict_pilot.py`, `audit_predictor_pairs.py`, `audit_training_collisions.py` | Reload/shas, символический control, split/action audit и конфликты целей |
| Интервенционный development | `src/phoneme_embeddings/vtl.py`, `scripts/*vtl*.py` | Coupled-noise синтез, endpoint-only обучение и независимые диагностики H4 |
| Интерфейс | `web_app.py`, `*_view.py`, `graph_editor/` | Обработка, просмотр, граф, экспериментальные формы |
| Исследовательские инструменты | `scripts/` | Записи экспериментов, рисунки, сборка и проверки |

## Правила хранения

`paper/sources/raw` — исходные публикации; `paper/sources/analysis` — наша интерпретация. `experiments/runs` — собственные измерения; `experiments/imported` — исторические. `experiments/plans` и OpenSpec changes — будущее. Большие корпуса, embeddings и веса находятся вне Git, а их идентификаторы и SHA256 — в манифестах.

Не копировать числа вручную между несколькими сводками: первичная таблица живёт в записи эксперимента, рисунок и TeX-таблица строятся из неё. README остаётся навигацией, подробная эксплуатация приложения — в [APP_GUIDE.md](APP_GUIDE.md).
