# Research records Specification

## Purpose

Сохранять проверяемую историю экспериментов без включения тяжёлых данных в Git.

## Requirements

### Requirement: Provenance manifest
Каждый завершённый результат SHALL иметь manifest.json с версией кода, хешами исходников, окружением, данными, моделями, случайностью, командами воспроизведения и хешами артефактов.

#### Scenario: Deterministic audit
- **WHEN** регистрируется аудит без обучения
- **THEN** models и seeds могут быть пустыми, а randomness.note объясняет отсутствие случайных операций.

#### Scenario: Uncommitted implementation
- **WHEN** code.dirty равен true
- **THEN** запись содержит проверяемый снимок использованных исходников и их SHA256, а commit не объявляется полной версией запуска.

### Requirement: Retained results
Проект SHALL хранить тексты результатов, таблицы CSV/JSON, исходники построения графиков и векторные SVG/PDF; тяжёлые аудио, embeddings и checkpoint остаются внешними с идентификаторами и хешами.

#### Scenario: Cache cleanup
- **WHEN** удаляется локальный кэш данных или весов
- **THEN** описание, манифест, таблицы и рисунки эксперимента остаются доступными в Git.

### Requirement: Imported evidence
Исторические результаты SHALL иметь статус imported и указание исходного commit, набора меток и ограничений оценки.

#### Scenario: Legacy classifier table
- **WHEN** цитируются метрики восстановленного classifier
- **THEN** таблица не обозначается новым экспериментом predictor и не предполагает одинаковые тестовые поднаборы разных classifier.
