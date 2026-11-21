---
aliases: [Speech-JEPA Base, HAMLET SpeechJEPA]
tags: [ssl, jepa, speech, jd2-candidate]
year: 2026
authors: [HAMLET Lab]
status: tested
license: BSD-3-Clause
revision: 11d06c8e2193c390d4cbef888a56383c12796036
---

# Speech-JEPA

**Speech-JEPA: A Joint-Embedding Predictive Architecture for Self-Supervised Learning of Speech Representations.** Релиз HAMLET Lab, октябрь 2026. Выбранные веса заменены 17 ноября 2026 на чекпойнт после 375 тыс. обновлений. Отдельная статья для этой версии не найдена. PDF в папке — техническая карточка AWM по первичным материалам. [[Speech-JEPA.pdf|Техническая карточка PDF]] · [Код и рецепт](https://github.com/labhamlet/SpeechJEPA) · [История релизов](https://huggingface.co/labhamlet/speech-jepa-base/commits/main)

## Особенность, данные и архитектура

Предобучение на **960 ч LibriSpeech** без транскрипций. Студент получает сигнал с маскированными интервалами. Лёгкий свёрточный предиктор восстанавливает непрерывные цель-векторы на скрытых позициях. Цель — среднее восьми верхних слоёв EMA-учителя с нормировкой по записи. В ходе инференса доступны выходы всех 12 блоков и вход Transformer.

- 89,7 млн параметров основного энкодера. Моно 16 кГц. Семь временных свёрток с валидными окнами, шаг 320 отсчётов = 20 мс, локальное рецептивное поле 400 отсчётов = 25 мс.
- Transformer 12 × 768, 12 голов, RoPE, post-norm. На входе штатного препроцессора — нормировка целой записи. Полный Transformer использует двусторонний контекст.
- На 140 мс после ресемплинга ожидается 6 валидных кадров, на записи JD2 1,23 с — 61. Центр кадра `i` по свёрткам — `(320*i+199.5)/16000` секунд. [Конфигурация закреплённой ревизии](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/config.json) · [Код инференса](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/modeling_speech_jepa.py)

## Метрики и связи

Карточка базового энкодера не содержит опубликованных результатов PER или WER. Авторы отдельно выпустили производные модели CTC с разным количеством транскрипций. Числа распознавания после дообучения и качество замороженного энкодера в AWM — разные условия. В официальном коде явно указаны data2vec 2.0 и JEPA-реализация Pierre Guetschel. Архитектурно сравнение ближе всего к [[HuBERT-Soft]], [[ContentVec]] и [[Pantagruel]]. [[WavJEPA]] той же лаборатории обучен для общего аудио. [Карточка энкодера](https://huggingface.co/labhamlet/speech-jepa-base) · [data2vec 2.0](https://arxiv.org/abs/2212.07525)

## Веса

- `model.safetensors` · 358 632 360 байт · SHA256 `6d9b5b745b2b8fca42ee16d9993facad89be9baf784224671b0839638ae4a4aa`. [Скачать закреплённый энкодер](https://huggingface.co/labhamlet/speech-jepa-base/resolve/11d06c8e2193c390d4cbef888a56383c12796036/model.safetensors)
- Отдельно доступны EMA-учитель и предиктор предобучения. Они предсказывают маскированный звук по контексту и не получают команду артикулятора. [Файлы ревизии](https://huggingface.co/labhamlet/speech-jepa-base/tree/11d06c8e2193c390d4cbef888a56383c12796036)

## В AWM

Веса скачаны в `local-models/speech-jepa-base`, SHA256 совпал. На обучающих WAV всех четырёх семейств JD2 подтверждены 6 и 61 кадр, 768 измерений и конечные значения на каждом из 13 выходов. Для полноценного теста выбран L12. [Технический прогон](../../../../experiments/runs/2026-11-21_h4-speech-jepa-continuous-routes/preflight.json) · [Протокол](../../../../experiments/plans/H4_SPEECH_JEPA_ROUTE_TEST.md)

На закрытой панели ни одна общая цель не прошла критерий различимости от одиночных действий. Для назначения эффектов [t] → [n] и [p] → [k] все условные сети дали 0/48. У [i] → [u] лучшая дала 44/48 и сохранила точность с чужой основой. H4 для проверенных операторов нарушена по реакции на состояние. Точность композиции при непригодном эталоне остаётся без подтверждающей оценки. [Отчёт AWM](../../../../experiments/runs/2026-11-21_h4-speech-jepa-continuous-routes/README.md)
