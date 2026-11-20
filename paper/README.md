# Статья AWM

`current.pdf` — актуальная развёрнутая исследовательская рукопись: постановка, аудит, протокол, полное B1-извлечение, individual-segment и controlled-VTL серии, кривые ёмкости/глубины и ограничения идентифицируемости. В закрытом тесте JD2 все 18 предикторов HuBERT-Soft с командами нарушили необходимый критерий H4 для сдвига второго резонанса тракта. На отдельной спектральной шкале для TCY у гласной u три модели остались совместимы с порогом. Текст сначала ведётся подробно; сокращение под публикацию будет отдельной работой с сохранением полного отчёта.

## Структура

- `main.tex`, `sections/` — текст и формулы.
- `references.bib` — библиография.
- `sources/raw/` — исходные PDF публикаций; `sources/manifest.json` содержит URL, версию и SHA256.
- `sources/analysis/` — Markdown-анализ каждого источника: содержание, роль и ограничения для нашей гипотезы.
- `figures/` — лёгкие SVG и PDF; общие схемы строит `scripts/generate_research_figures.py`, экспериментальные — `scripts/render_*_report.py` по JSON/CSV соответствующих runs.
- `tables/` — TeX-таблицы. В приложении A приведены матрицы одношаговых переходов, разбор ш ↔ щ с пересчётом по альтернативной кодировке и каталог всех пар. В CSV каждое направление занимает отдельную строку. Команда `python scripts/render_formal_transition_appendix.py` из корня проекта воспроизводит все таблицы из словаря B1, а параметр `--check` сверяет их с сохранёнными файлами.
- `build_manifest.json` — хеши исходников и PDF. Временный `build/` исключён из Git.

## Сборка

Из корня репозитория:

```powershell
.\scripts\research.ps1 build
.\scripts\research.ps1 check
```

Обёртка использует uv, Python 3.13 и requirements-research.lock, не полагаясь на старый системный `python`. В активированном окружении также доступны прямые команды `python scripts/build_paper.py` и `python scripts/build_paper.py --check`.

Нужны Python 3.10+, XeLaTeX и BibTeX (MiKTeX или TeX Live), пакеты fontspec/polyglossia/graphicx/booktabs/amsmath/hyperref. В Windows используется установленный Times New Roman из C:/Windows/Fonts, на других системах — DejaVu Serif. Скрипт использует установленное окружение без изменения системных настроек.

Для обновления рисунков: `.\scripts\research.ps1 figures`, затем повторить сборку. Для точного повторения используйте Python 3.13 и версии из requirements-research.lock.

Эта команда обновляет общие схемы. Численные таблицы, экспериментальные рисунки и TeX-секции восстанавливаются командами `render_*` из commands.txt/commands.executed.txt нужной записи в experiments/runs. После генерации обновить inventory этой записи, сохраняя исходный execution snapshot, и пересобрать PDF.

Не редактировать current.pdf вручную. После изменения текста, библиографии, таблиц или рисунков выполнить сборку. `validate_research.py` отклоняет устаревший PDF.
