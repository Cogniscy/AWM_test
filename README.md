# AWM — фонетические преобразования акустических эмбеддингов

Исследуем, может ли небольшой общий предиктор изменять фонетические признаки в пространстве замороженного encoder и переносить известные действия на новые фонемы и пути.

**Сейчас:** полное B1-извлечение и проверка 36 839 записей завершены. Выполнены 72 прогона ёмкости, 8 контролей глубины и отдельная VTL-серия со скрытыми атомарными targets. Вариация путей помогает композициям, но сильный symbolic baseline остаётся лучше; обнаружены ограничения самой постановки случайных target-произнесений. Минимальная достаточная сеть и H4 пока не подтверждены, final test закрыт. [Отчёты и ограничения](experiments/INDEX.md); [развёрнутая рукопись](paper/current.pdf).

## Начать здесь

| Нужно | Документ |
|---|---|
| Понять текущее состояние | [Статус исследования](openspec/STATUS.md) |
| Увидеть ближайшие этапы | [Дорожная карта](openspec/ROADMAP.md) |
| Найти нужную часть проекта | [Карта проекта](docs/PROJECT_MAP.md) |
| Посмотреть результаты и их происхождение | [Индекс экспериментов](experiments/INDEX.md) |
| Прочитать рукопись | [Актуальный PDF](paper/current.pdf) · [исходники и сборка](paper/README.md) |
| Изучить литературу | [BibTeX](paper/references.bib) · [исходные PDF](paper/sources/raw/) · [анализ в Markdown](paper/sources/analysis/) |
| Запустить приложение | [Подробное руководство](docs/APP_GUIDE.md) |

## Структура

```text
openspec/       требования, статус, планы и изменения
paper/          TeX, библиография, источники, SVG/PDF, current.pdf
experiments/    выполненные проверки, импортированные результаты и планы
src/            извлечение, encoder, разметка и classifier
configs/        версии настроек encoder и графа
scripts/        воспроизведение, рисунки, сборка и проверки
tests/          проверяемое поведение и целостность результатов
docs/           карта проекта и эксплуатация приложения
graph_editor/   редактор фонетического графа
```

У каждой области своё назначение: результаты находятся в experiments, текст статьи — в paper, будущие изменения — в OpenSpec. Корпуса, embeddings и checkpoint не дублируются в Git; их версии, SHA256 и инструкции получения сохраняются в манифестах.

## Рабочий цикл

Ближайшая работа: [план получения эмбеддингов, обучения и анализа](experiments/plans/EXECUTION_PLAN.md).

Научная граница утверждений: [критерии акустической модели мира](docs/AWM_CRITERIA.md). Текущий объект — encoder + предиктор; H4 требует интервенционного теста, H5 отложена.

1. Прочитать статус и относящуюся к задаче спецификацию.
2. Для существенного изменения оформить OpenSpec change с proposal, design, specs и tasks.
3. Зарегистрировать эксперимент: версия кода, данные, модели, split, seeds и окружение.
4. Сохранить описание, CSV/JSON, векторные SVG/PDF и исходники их построения.
5. Обновить TeX, собрать current.pdf и пройти проверки.

Текущий следующий этап: [compositional-phoneme-benchmark](openspec/changes/compositional-phoneme-benchmark/proposal.md). [Список задач](openspec/changes/compositional-phoneme-benchmark/tasks.md) отделён от уже выполненных результатов.

## Основные команды

В Windows из корня репозитория, с uv и установленным XeLaTeX/BibTeX. Обёртка сама выбирает Python 3.13 и зафиксированные зависимости:

```powershell
.\scripts\research.ps1 build
.\scripts\research.ps1 check
.\scripts\research.ps1 test
```

Прямые команды Python описаны в [руководстве статьи](paper/README.md). Зависимости и их хеши закреплены в [requirements-research.lock](requirements-research.lock), исходный список — [requirements-research.txt](requirements-research.txt). Создание нового planned запуска в активированном исследовательском окружении:

```powershell
python scripts/new_experiment.py 2026-11-20_devoice-seed17 --seed 17 --config experiments/plans/predictor_capacity.json
```

OpenSpec установлен в версии **2.0.0**. На новой машине: `npm install -g @fission-ai/openspec@2.0.0` с Node.js 22.12+, затем `openspec init --tools codex --language Russian`. В Windows доступен `openspec.cmd`. В Codex — `$openspec-propose` или соответствующий skill в desktop.

## Проверки и история

Проверяются хеши результатов и источников, снимки кода, наличие векторных форматов и свежесть PDF. GitHub Actions повторяет лёгкие тесты и проверку артефактов при push/PR; веса и GPU для этого не нужны.

Правила работы — [AGENTS.md](AGENTS.md). Последние изменения — [CHANGELOG.md](CHANGELOG.md). Исходное приложение и его исторические условия запуска описаны в [APP_GUIDE.md](docs/APP_GUIDE.md).
