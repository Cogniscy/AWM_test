---
aliases: [Pantagruel Speech, Pantagruel Base-14K]
tags: [ssl, jepa, data2vec, speech, french]
year: 2026
authors: [Phuong-Hang Le, Valentin Pelloin, Arnault Chatelain, Maryem Bouziane, Mohammed Ghennai, Qianwen Guan, Kirill Milintsevich, Salima Mdhaffar, Aidan Mannion, Nils Defauw, Shuyue Gu, Alexandre Daniel Audibert, Marco Dinarelli, Yannick Estève, Lorraine Goeuriot, Steffen Lalande, Nicolas Hervé, Maximin Coavoux, François Portet, Étienne Ollion, Marie Candito, Maxime Peyrard, Solange Rossato, Benjamin Lecouteux, Aurélie Nardy, Gilles Sérasset, Vincent Segonne, Solène Evain, Diandra Fabre, Didier Schwab]
status: downloadable
license: CC-BY-NC-SA-2.0
revision: 7e45da3d3002637a204f5282c8377e4a14fa2df1
---

# Pantagruel

**Pantagruel: Unified Self-Supervised Encoders for French Text and Speech.** Phuong-Hang Le, Valentin Pelloin, Arnault Chatelain и соавторы, LREC 2026. [[Pantagruel.pdf|Статья PDF]] · [ACL Anthology](https://aclanthology.org/2026.lrec-1.799/) · [Карточка Speech Base-14K](https://huggingface.co/PantagrueLLM/speech-base-14K)

## Особенность, данные и архитектура

Отдельные энкодеры для французской речи и текста используют унифицированную цель data2vec 2.0. Студент предсказывает непрерывные скрытые представления полного входа от EMA-учителя по видимому контексту. С этой точки зрения авторы прямо относят архитектуру к JEPA. В AWM интересует только речевой чекпойнт.

- Base-14K — около 93 млн параметров, waveform 16 кГц, свёрточный шаг 20 мс, 12 слоёв ширины 768. Для послойного сравнения фиксируем, какие активации возвращает конкретная HF-обёртка.
- Base-14K обучался на французском корпусе LeBenchmark около 14 тыс. часов. В семействе есть Base-1K и Large на 14K и 114K; дополнительные 100 тыс. часов Large-114K происходят из INA-100k. [Статья, разделы 3–5](https://aclanthology.org/2026.lrec-1.799.pdf)

## Метрики и связи

После настройки ASR на французском Common Voice 6.1 Base-14K даёт WER 8,46% на dev и 9,94% на test. В статье сравнивается с французским LeBenchmark и рассматривает [[HuBERT]], wav2vec 2.0, data2vec и JEPA; по цели ближе всего к [[Speech-JEPA]]. По обучающему языку составляет иной контроль. Объём данных и язык меняются одновременно, поэтому прямое сравнение не изолирует эффект французского. [Таблица 4 и карточка модели](https://huggingface.co/PantagrueLLM/speech-base-14K)

## Веса

`model.safetensors` · 372 672 520 байт · SHA256 `5dbcf213fe3788463d7943517104f440757db6d376ad1f2cafda3dde5e47dbc5`. Лицензия релиза CC BY-NC-SA 2.0. [Скачать закреплённую версию](https://huggingface.co/PantagrueLLM/speech-base-14K/resolve/7e45da3d3002637a204f5282c8377e4a14fa2df1/model.safetensors)
