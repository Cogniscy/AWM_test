---
aliases: [Audio-JEPA ICME, Audio-JEPA-base]
tags: [ssl, jepa, spectrogram, general-audio]
year: 2025
authors: [Ludovic Tuncay, Etienne Labbé, Emmanouil Benetos, Thomas Pellegrini]
status: downloadable
license: MIT
---

# Audio-JEPA

**Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning.** ICME 2025, обновлённый релиз энкодера 2026. [[Audio-JEPA.pdf|Статья PDF]] · [Код статьи](https://github.com/LudovicTuncay/Audio-JEPA) · [Код обновлённого релиза](https://github.com/LudovicTuncay/audio-embeddings)

## Особенность, данные и архитектура

Перенос I-JEPA на mel-спектрограммы. Контекстный ViT видит видимые патчи, EMA-учитель видит всю спектрограмму. Предиктор обучается MSE по скрытым патчам. В исходной статье энкодер 12 слоёв, 768 измерений, 12 голов, 85,4 млн параметров. Предиктор 6 слоёв и 11,3 млн параметров.

Исходный релиз обучен на 10-секундных фрагментах AudioSet при 32 кГц, 100 тыс. обновлений. Обновлённый Base обучен при 16 кГц и 200 тыс. обновлений. У Base нативный временной шаг 625 мс после объединения частотных патчей. На окне JD2 140 мс получается один частично дополненный вектор. Клип 1,23 с даёт около двух временных столбцов. Это ограничивает разделение начала, середины и конца. [Карточка нового Base](https://huggingface.co/ltuncay/Audio-JEPA-base) · [Код временной сетки](https://huggingface.co/ltuncay/Audio-JEPA-base/blob/e5d4bcf5a3ce2ea48fb425869b5a1b68bf1a7017/adapters.py)

## Метрики и связи

В версии статьи на X-ARES с лёгкой MLP-головой LibriSpeech-MF 0,883 и ESC-50 0,338. В карточке обновлённого Base агрегат X-ARES Speech 29,64 из 100, у data2vec в той же таблице 50,62. Две строки описывают разные релизы. Авторы цитируют I-JEPA, A-JEPA, data2vec, [[HuBERT]], WavLM и M2D. [[WavJEPA]] даёт независимое сравнение того же семейства целей с waveform и более плотной сеткой. [Статья, таблица II](https://arxiv.org/pdf/2507.02915) · [X-ARES для нового Base](https://huggingface.co/ltuncay/Audio-JEPA-base#x-ares-results)

## Веса

- ICME · 728 081 348 байт · SHA256 `1e8550656a874592ba127bfc8b5c7098b184a479d67ae453d2baaac73c85d9ec`. [Чекпойнт статьи](https://huggingface.co/ltuncay/Audio-JEPA/resolve/c65d33bfdef48ccfada785493f3cc0db7409c06f/JEPA.ckpt)
- Base 16 кГц · 341 956 216 байт · SHA256 `bf1cf136e3307ea9e0cf1242e5edfc86d82708206d12f009d86e0b955f40633d`. [Обновлённые веса](https://huggingface.co/ltuncay/Audio-JEPA-base/resolve/e5d4bcf5a3ce2ea48fb425869b5a1b68bf1a7017/model.safetensors)
