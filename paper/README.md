# Статья AWM

`current.pdf` — актуальная развёрнутая исследовательская рукопись: постановка, аудит, протокол, пилот извлечения и 18 технических прогонов предиктора. Подтверждающих результатов переноса/H4 пока нет. Текст сначала ведётся подробно; сокращение под публикацию будет отдельной работой с сохранением полного отчёта.

## Структура

- `main.tex`, `sections/` — текст и формулы.
- `references.bib` — библиография.
- `sources/raw/` — исходные PDF публикаций; `sources/manifest.json` содержит URL, версию и SHA256.
- `sources/analysis/` — Markdown-анализ каждого источника: содержание, роль и ограничения для нашей гипотезы.
- `figures/` — лёгкие SVG и PDF; исходники построения — `scripts/generate_research_figures.py`.
- `tables/` — TeX-таблицы, связанные с сохранёнными результатами экспериментов.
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

Не редактировать current.pdf вручную. После изменения текста, библиографии, таблиц или рисунков выполнить сборку. `validate_research.py` отклоняет устаревший PDF.
