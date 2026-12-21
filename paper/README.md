# Статья AWM

[Краткая статья](current.pdf) «Перенос артикуляционных действий в акустических представлениях» собрана из [main.tex](main.tex) и [article/](article/). Раздел 6 включает [открытый пилот с правилами перехода](../experiments/runs/2026-12-21_transition-rules/README.md), рисунок 6. В разделе 6.5 и на рисунке 7 дана [независимая проверка на девяти входах](../experiments/runs/2026-12-21_rules-transfer/README.md). Раздел 6.6 и рисунок 8 содержат [результаты эксперимента 2 с заменой оператора](../experiments/runs/2026-12-21_peft-transfer/README.md).

[Развёрнутая рукопись](extended.pdf) от 29 ноября 2026 года сохранена как материал для диссертации и приложений. Файлы extended.pdf и [extended.tex](extended.tex) совпадают с current.pdf и main.tex коммита 808057c. Для точного восстановления всех исходников этой редакции используйте данный коммит. Обе редакции используют общие рисунки и библиографию.

## Данные краткой статьи

- [Рис. 1. CORPRES](../experiments/runs/2026-11-21_corpres-route-transfer/README.md)
- [Рис. 2. Звонкость](../experiments/runs/2026-11-23_jd2-ssl-voicing/README.md)
- [Рис. 3. Сопоставление проверок](../experiments/runs/2026-11-29_h4-evidence-map/README.md)
- [Рис. 4–5 и табл. 1–3. Закрытый тест TCY и LP](../experiments/runs/2026-11-29_h4-atomic-composition/README.md) и [кривая обучения](../experiments/runs/2026-11-29_h4-atomic-composition/tables/dev_learning_curve.csv)
- [Табл. 2. Дополнительная диагностика SSL на уже оценённой выборке](../experiments/runs/2026-11-29_h4-ssl-explicit-response/README.md)

## Структура

- `extended.tex`, `sections/` — текст и формулы развёрнутой рукописи.
- `references.bib` — библиография.
- `sources/raw/` — исходные PDF публикаций; `sources/manifest.json` содержит URL, версию и SHA256.
- `sources/analysis/` — Markdown-анализ каждого источника: содержание, роль и ограничения для нашей гипотезы.
- `figures/` — лёгкие SVG и PDF; общие схемы строит `scripts/generate_research_figures.py`, экспериментальные — `scripts/render_*_report.py` по JSON/CSV соответствующих runs.
- `tables/` — TeX-таблицы. В приложении A развёрнутой рукописи приведены матрицы одношаговых переходов, разбор ш ↔ щ с пересчётом по альтернативной кодировке и каталог всех пар. В CSV каждое направление занимает отдельную строку. Команда `python scripts/render_formal_transition_appendix.py` из корня проекта воспроизводит все таблицы из словаря B1, а параметр `--check` сверяет их с сохранёнными файлами.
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

Эта команда обновляет общие схемы. Таблицы краткой статьи сверяются с CSV выше. Численные таблицы развёрнутой рукописи, экспериментальные рисунки и TeX-секции восстанавливаются командами `render_*` из commands.txt/commands.executed.txt нужной записи в experiments/runs. После генерации обновить inventory этой записи, сохраняя исходный execution snapshot, и пересобрать PDF.

Не редактировать current.pdf вручную. После изменения текста, библиографии, таблиц или рисунков выполнить сборку. `validate_research.py` отклоняет устаревший PDF.
