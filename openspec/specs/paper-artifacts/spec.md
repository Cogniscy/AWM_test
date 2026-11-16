# Paper artifacts Specification

## Purpose

Поддерживать собираемую статью, проверяемые источники и актуальный PDF.

## Requirements

### Requirement: Source bibliography
Каталог paper SHALL содержать BibTeX, сырые публикации с URL и SHA256, анализ каждого источника в Markdown и TeX-исходники рукописи.

#### Scenario: New cited work
- **WHEN** в статью добавляется публикация
- **THEN** её citation key соответствует references.bib, а сохранённый исходник и анализ имеют запись в источниковом манифесте.

### Requirement: Current PDF
paper/current.pdf SHALL соответствовать текущим TeX, библиографии, таблицам и рисункам; build_manifest.json фиксирует их хеши и хеш PDF.

#### Scenario: Stale manuscript
- **WHEN** TeX или используемый рисунок изменён после сборки
- **THEN** проверка freshness завершается ошибкой до пересборки PDF.

### Requirement: Vector figures
Научные рисунки SHALL храниться в SVG и PDF вместе с кодом построения и таблицей исходных значений.

#### Scenario: Corpus plot
- **WHEN** публикуется график длительностей по дикторам
- **THEN** значения происходят из сохранённой таблицы аудита, а рисунок не содержит выдуманных результатов обучения.
