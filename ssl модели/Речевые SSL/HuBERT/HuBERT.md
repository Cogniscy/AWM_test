---
aliases: [Hubert, Hidden-Unit BERT]
tags: [ssl, speech, masked-prediction]
year: 2021
authors: [Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, Abdelrahman Mohamed]
status: reference
---

# HuBERT

**HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units** · IEEE/ACM TASLP, 2021. [[HuBERT.pdf|Статья PDF]] · [arXiv](https://arxiv.org/abs/2106.07447) · [Fairseq](https://github.com/facebookresearch/fairseq/tree/main/examples/hubert)

## Особенность и архитектура

Маскирует участки свёрточного представления сигнала и предсказывает на них дискретные псевдометки. Первая кластеризация использует MFCC, последующие могут использовать промежуточные скрытые слои предыдущей итерации. Кластеры достаточно воспроизводимо группируют похожие участки, даже если их идентификаторы не соответствуют фонемам один к одному.

- Base принимает waveform 16 кГц, свёрточный фронтенд даёт шаг 20 мс. Далее 12 слоёв Transformer ширины 768 и голова классификации скрытых единиц.
- Base обучали на LibriSpeech 960 ч. Large и X-Large обучали на Libri-Light 60 тыс. часов.

## Метрики

В статье X-Large улучшает предыдущую систему wav2vec 2.0 до 19% относительно по WER на `dev-other` и до 13% относительно на `test-other` при настройке на 10 мин–1 ч размеченной речи. Это сравнение после настройки ASR. [Статья, аннотация и раздел V](https://arxiv.org/pdf/2106.07447)

## Связи и кого цитирует

Родственные механизмы маскирования и представлений обсуждаются через BERT, SpanBERT, CPC и wav2vec 2.0. [[HuBERT-Soft]] использует HuBERT как основу для непрерывных единиц голосового преобразования. [[ContentVec]] сохраняет HuBERT-подобный протокол и меняет работу с вариативностью диктора.

## В AWM

Статья HuBERT описывает архитектурную основу. Запуски AWM на JD2 относятся к конкретному 256-мерному [[HuBERT-Soft]].
