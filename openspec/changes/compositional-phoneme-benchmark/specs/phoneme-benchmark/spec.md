# Phoneme benchmark Delta

## Purpose

Проверять переносимость дискретных фонетических действий над замороженными акустическими представлениями при ограниченной ёмкости предиктора.

## ADDED Requirements

### Requirement: Extraction pilot gate
Benchmark SHALL выполнять полное извлечение для нового протокола только после development-пилота с проверкой alignment, QA, resume и измерением времени/памяти/объёма. Исторический classifier не является обязательной зависимостью самого extraction.

#### Scenario: Missing classifier weights
- **WHEN** encoder проверен, а старые classifier weights недоступны
- **THEN** extraction может продолжаться, исторические метрики остаются unavailable, а альтернативный evaluator требует собственного train/validation-протокола.

#### Scenario: Full extraction readiness
- **WHEN** пилот выявил ошибки временной привязки или невалидные embeddings
- **THEN** полный прогон не начинается до исправления и повторной проверки, а пропуски данных получают явные причины.

### Requirement: Scoped world model claim
Benchmark SHALL допускать утверждение об ограниченной акустической модели мира E+T только при прохождении всех предзарегистрированных критериев C1–C4 из docs/AWM_CRITERIA.md на интервенционном эталоне; H5 исключается из текущего решения.

#### Scenario: Observational results only
- **WHEN** доступны только пары произнесений CORPRES
- **THEN** результат описывается как наблюдательная композиционная модель, а H4 остаётся непроверенной.

#### Scenario: Statistical uncertainty
- **WHEN** обязательная доверительная граница пересекает заранее установленный порог
- **THEN** критерий считается неопределённым, а отсутствие значимого различия не трактуется как эквивалентность.

#### Scenario: Composite supervision
- **WHEN** обучение использует концы составных изменений
- **THEN** атомарный смысл проверяется на независимых промежуточных и атомарных интервенционных targets, включая допустимые состояния вне фонемного инвентаря.

### Requirement: Versioned annotation protocol
Benchmark SHALL различать legacy B2 и новый B1-протокол, фиксируя исходную разметку, временную сетку, фильтрацию и pooling в манифесте.

#### Scenario: Historical reproduction
- **WHEN** воспроизводится старый classifier
- **THEN** используется его сохранённый протокол, а изменения разметки не применяются молча.

### Requirement: Application holdout
Benchmark SHALL разделять train, validation и test по целым применениям действий, независимо от дополнительных разбиений по диктору и контексту.

#### Scenario: Unseen devoice application
- **WHEN** d→t отложен в test
- **THEN** этот переход отсутствует во всех обучающих путях, а devoice представлен другими допустимыми парами.

### Requirement: Shared sequential predictor
Предиктор SHALL использовать общие параметры на каждом шаге допустимого пути и поддерживать обучение с MSE только на конечном embedding.

#### Scenario: Two valid orders
- **WHEN** два допустимых пути ведут к одному конечному состоянию
- **THEN** оцениваются оба пути, конечная фонема и промежуточные состояния без требования физически необоснованной коммутативности.

### Requirement: Capacity controlled comparison
Benchmark SHALL сравнивать фиксированные бюджеты параметров, seeds, данные и вычислительные шаги для моделей без условия, с фиксированным путём и с вариативными путями.

#### Scenario: Minimal model selection
- **WHEN** выбирается минимальная сеть
- **THEN** порог качества и выбор конфигурации определяются по validation до просмотра final test.

### Requirement: Target correctness
Benchmark SHALL сообщать MSE, ошибку frozen classifier, качество classifier на реальных target-векторах и эффект относительно заранее заданных controls.

#### Scenario: Prototype collapse
- **WHEN** регрессия даёт низкий MSE, но неправильную целевую фонему
- **THEN** результат не отмечается успешным фонетическим преобразованием.
