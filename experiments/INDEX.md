# Индекс экспериментов

Статус **completed** означает выполненную проверку; **imported** — сохранённый исторический результат; **planned** — только план. Числа разных задач не объединяются в одну таблицу качества predictor.

| Запись | Статус | Что проверено | Основные материалы |
|---|---|---|---|
| [Аудит CORPRES](runs/2026-11-16_corpus-audit/README.md) | completed | Полный архив, уровни разметки, границы, дикторы, метки | [Итоги](runs/2026-11-16_corpus-audit/results/summary.json), [таблицы](runs/2026-11-16_corpus-audit/tables/), [SVG/PDF](runs/2026-11-16_corpus-audit/figures/), [манифест](runs/2026-11-16_corpus-audit/manifest.json) |
| [Проверки репозитория](runs/2026-11-16_repository-checks/README.md) | completed | Контрольные метки, граф, метрики матриц, unittest | [Результат](runs/2026-11-16_repository-checks/results/checks.json), [тесты](runs/2026-11-16_repository-checks/results/unittest.txt), [манифест](runs/2026-11-16_repository-checks/manifest.json) |
| [Восстановление classifier](imported/legacy-classifier-recovery/README.md) | imported | Сохранённая оценка прежних моделей на разных поднаборах | [Метрики](imported/legacy-classifier-recovery/results/metrics.json), [матрицы](imported/legacy-classifier-recovery/results/), [манифест](imported/legacy-classifier-recovery/manifest.json) |
| [Ёмкость и композиции](plans/predictor_capacity.json) | planned | Будущая серия; результатов обучения пока нет | [OpenSpec proposal](../openspec/changes/compositional-phoneme-benchmark/proposal.md), [задачи](../openspec/changes/compositional-phoneme-benchmark/tasks.md) |

## Как читать запись

Сначала README: вопрос, результат и ограничения. Затем таблицы и рисунки. Для воспроизведения — manifest.json, environment.json и reproduce/. Формат и создание новой записи описаны в [руководстве](README.md).

Актуальная статья использует только явно указанные сохранённые записи. Перед добавлением нового результата обновить этот индекс и проверить хеши.
