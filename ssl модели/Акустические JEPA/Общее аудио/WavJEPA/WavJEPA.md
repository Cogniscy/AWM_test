---
aliases: [WavJEPA Base, WavJEPA-Nat]
tags: [ssl, jepa, waveform, general-audio, jd2-candidate]
year: 2025
authors: [Goksenin Yuksel, Pierre Guetschel, Michael Tangermann, Marcel van Gerven, Kiki van der Heijden]
status: tested
license: MIT
---

# WavJEPA

**WavJEPA: Semantic learning unlocks robust audio foundation models for raw waveforms.** Препринт 2025, ICLR 2026. [[WavJEPA.pdf|Статья PDF]] · [OpenReview](https://openreview.net/forum?id=KHcSu8HSh9) · [Код](https://github.com/labhamlet/wavjepa)

## Особенность, данные и архитектура

Начинает с waveform, предсказывает латентные блоки EMA-учителя, кодирующего полный вход. Предиктор получает видимые токены и позиции требуемых блоков. Для Base использовали 1,74 млн десятисекундных фрагментов AudioSet, окна обучения около 2 с. WavJEPA-Nat использует симулированные сцены с шумом, реверберацией и пространственными каналами.

- Моно 16 кГц, свёртки с шагом 160 отсчётов, 10 мс, выход 768 измерений. Геометрия опубликованной конфигурации даёт поле 240 отсчётов (15 мс), в тексте статьи указано 12,5 мс. Для точного тайминга используем конфигурацию и код релиза.
- Штатная обёртка работает блоками около 2,01 с с правым дополнением и нормировкой по среднему и стандартному отклонению всего дополненного блока. На 140 мс она может вернуть 14 кадров, из них 13 полностью покрыты исходным сигналом. Для JD2 важны позиции свёрточных центров и исключение края после паддинга. [Конфигурация](https://huggingface.co/labhamlet/wavjepa-base/blob/6be4a5093f6c9adbbd55e00b6e5b8f067aa03345/config.json) · [Инференс](https://huggingface.co/labhamlet/wavjepa-base/blob/6be4a5093f6c9adbbd55e00b6e5b8f067aa03345/model.py)

## Метрики и связи

В HEAR авторы сообщают агрегат `s(m)` 66,0 для Base и 90,0 на пятичасовой задаче keyword spotting Speech Commands. Речевой HuBERT Base в той же таблице даёт соответственно 47,3 и 94,0. Это бенчмарки общего звука и речи. Работа опирается на I-JEPA и V-JEPA, сравнивается с [[HuBERT]], wav2vec 2.0, WavLM и data2vec. Для проверки артикуляции [[Speech-JEPA]] ближе по обучающему домену, а WavJEPA даёт вдвое более частый свёрточный шаг. [Статья, таблицы 1–4](https://arxiv.org/pdf/2509.23238)

## Веса

- Base · 785 248 328 байт · SHA256 `988546976c453353c14ebb0798f275ea5eb95270d75eed506ea455c5b49f6be0`. [Скачать Base](https://huggingface.co/labhamlet/wavjepa-base/resolve/6be4a5093f6c9adbbd55e00b6e5b8f067aa03345/model.safetensors)
- Nat Base · 800 875 480 байт · SHA256 `7a37a5c507ca1d75d093895c840e3b225ca41076d017bbafd0be3850ccf97267`. [Скачать Nat](https://huggingface.co/labhamlet/wavjepa-nat-base/resolve/15d95ff67fa98117b17e83a1653bbca97877ff6f/model.safetensors)

## В AWM

Монофонический Base загружен в `local-models/wavjepa-base` с совпавшим SHA256. Для L12 подтверждены 13 кадров в изолированном окне 140 мс и 122 в полном сигнале 1,23 с. Исключение неполных кадров из внимания сверено с полной маской. [Техническая проверка](../../../../experiments/runs/2026-11-21_h4-wavjepa-continuous-routes/preflight.json) · [Протокол](../../../../experiments/plans/H4_WAVJEPA_ROUTE_TEST.md)

На [t] → [n] истинные цели квалифицированы на 48/48 новых основах. Пригодность цели позволила отвергнуть точность композиции у всех девяти условных операторов (0/48). Повторная проверка исключила из решения по реакции семьи [t] → [n] и [p] → [k], поскольку наблюдения до команды совпадают. Для проверенных связок WavJEPA L12 и внешних MLP H4 отвергнута по композиции. [Аудит AWM](../../../../experiments/runs/2026-11-21_h4-route-observability-audit/README.md)
