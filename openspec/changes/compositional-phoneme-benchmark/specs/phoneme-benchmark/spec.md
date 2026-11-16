# Phoneme benchmark Delta

## Purpose

Проверять переносимость дискретных фонетических действий над замороженными акустическими представлениями при ограниченной ёмкости предиктора.

## ADDED Requirements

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
