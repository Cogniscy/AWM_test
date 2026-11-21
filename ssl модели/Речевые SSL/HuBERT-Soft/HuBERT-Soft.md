---
aliases: [HubertSoft, HuBERT soft units]
tags: [ssl, speech, voice-conversion, awm-tested]
year: 2022
authors: [Benjamin van Niekerk, Marc-André Carbonneau, Julian Zaïdi, Matthew Baas, Hugo Seuté, Herman Kamper]
status: tested
---

# HuBERT-Soft

**A Comparison of Discrete and Soft Speech Units for Improved Voice Conversion** · arXiv 2021, ICASSP 2022. [[HuBERT-Soft.pdf|Статья PDF]] · [arXiv](https://arxiv.org/abs/2111.02392) · [Реализация и веса](https://github.com/bshall/hubert)

## Особенность и архитектура

Непрерывное представление используется для предсказания распределения по дискретным целям, полученным кластеризацией. Эмбеддинг до классификации сохраняет больше информации о фонетическом содержании, чем жёсткий идентификатор одного кластера. В AWM используем свёрточный фронтенд, 12 блоков Transformer ширины 768, линейную проекцию 768 → 256 и относительную к сигналу сетку с шагом 20 мс при 16 кГц. Проекция выдаёт векторы единиц, перед вычислением классификационных вероятностей.

## Данные и метрики

Основа [[HuBERT]] и обучение soft-единиц используют LibriSpeech-960. Для целей HuBERT кодирует подвыборку говорящих из `train-clean-100`, представления кластеризуются. Метрики получены на преобразованной речи: для внутрианглийского преобразования HuBERT-Soft даёт WER 7,8%, PER 2,6% и MOS 4,15 ± 0,12. Это характеристики всей системы преобразования. [Статья, §§3–4 и таблица 1](https://arxiv.org/pdf/2111.02392)

## Связи и кого цитирует

Сравнивает представления [[HuBERT]] и CPC, ссылается на LibriSpeech и HiFi-GAN. [[ContentVec]] также стремится сохранить содержание при ослаблении информации о дикторе. В [[Speech-JEPA]] непрерывные целевые векторы входят непосредственно в функцию потерь.

## В AWM

- Веса `local-models/hubert-soft/hubert-soft-0d54a1f4.pt`, SHA256 `e82e7d079df05fe3aa535f6f7d42d309bdae1d2a53324e2b2386c56721f4f649`. [Файл v0.1](https://github.com/bshall/hubert/releases/download/v0.1/hubert-soft-0d54a1f4.pt)
- На JD2 общие цели [i] → [u] и [t] → [n] квалифицированы. У всех девяти условных MLP 0/48 совместных двухшаговых попаданий на каждой из этих семей. При одинаковом позднем звуке история меняла полноконтекстные векторы сверх допуска в 719/768 парных сравнений. [Отчёт AWM](../../../experiments/runs/2026-11-21_h4-hubert-continuous-routes/README.md)
