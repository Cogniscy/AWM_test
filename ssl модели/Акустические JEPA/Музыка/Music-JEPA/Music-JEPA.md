---
aliases: [Music JEPA, Piano JEPA]
tags: [ssl, jepa, music, action-conditioned]
year: 2026
authors: [Ziyu Wang, Kun Fang, Yann LeCun]
status: downloadable
license: CC-BY-NC-SA-4.0
revision: 358847e6514f51e8e6245890c2de6acca867a690
---

# Music-JEPA

**Music-JEPA: Learning a World Model of Sound from Action.** Препринт, июль 2026. [[Music-JEPA.pdf|Статья PDF]] · [arXiv](https://arxiv.org/abs/2607.22000) · [Реализация](https://github.com/ZZWaang/music-jepa)

## Особенность, данные и архитектура

Модель прогнозирует следующий двухсекундный фрагмент звучания фортепиано в латентном пространстве по предыдущему звуку и действиям. В действии доступны pianoroll и положение педали. Обучение проведено на парных аудио и MIDI MAESTRO v3.0.0. Энкодеры состояния и действия используют разные разбиения на патчи. Энкодер состояния — около 6 млн параметров, четыре блока ViT. Предиктор состояния читает действие через cross-attention и получает частично скрытое целевое состояние при предобучении. Цели задаёт EMA-учитель. AO-JEPA в статье служит сравнением с обучением по звуку. [Статья, разделы 3–4](https://arxiv.org/pdf/2607.22000)

## Метрики и связи

На различении настоящей будущей цели от сдвинутой по времени win rate 0,991 против 0,576 у AO-JEPA. На beat tracking F1 при допуске 100 мс 0,6599, у AO-JEPA 0,6325. В распознавании композитора top-1 0,354 против 0,406 у MERT. Авторы опираются на I-JEPA, V-JEPA и V-JEPA 2, цитируют MAESTRO и MERT. Для AWM полезна формулировка с явным действием: у [[Speech-JEPA]] и [[WavJEPA]] исходные веса обучают предсказание маскированных кадров из контекста. У Music-JEPA музыкальный домен и длительность состояния существенно отличаются от нашей речи JD2. [Статья, таблицы 1–2](https://arxiv.org/pdf/2607.22000)

## Веса

`music_jepa/model.ckpt` · 88 948 190 байт · SHA256 `2a0b4fc59fa42d45d1b06e0b7d6057693e19351f1202e8f943cebeaa29cf0b97`. Лицензия CC BY-NC-SA 4.0. [Скачать веса](https://huggingface.co/ZzWaang/music-jepa/resolve/358847e6514f51e8e6245890c2de6acca867a690/music_jepa/model.ckpt)
