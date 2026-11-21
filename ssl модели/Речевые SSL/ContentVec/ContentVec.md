---
aliases: [ContentVec legacy-500, ContentVec L0, ContentVec L12]
tags: [ssl, speech, speaker-disentanglement, awm-tested]
year: 2022
authors: [Kaizhi Qian, Yang Zhang, Heting Gao, Junrui Ni, Cheng-I Lai, David Cox, Mark Hasegawa-Johnson, Shiyu Chang]
status: tested
---

# ContentVec

**ContentVec: An Improved Self-Supervised Speech Representation by Disentangling Speakers** · ICML 2022. [[ContentVec.pdf|Статья PDF]] · [PMLR](https://proceedings.mlr.press/v162/qian22b.html) · [Реализация](https://github.com/auspicious3000/contentvec)

## Особенность и архитектура

Наследует предсказание маскированных единиц [[HuBERT]]. Уменьшает информацию о дикторе через преобразование голоса при получении учительских меток, контрастивную регуляризацию представлений и отдельное условие на диктора в предикторе. Фронтенд из семи свёрток, шаг 20 мс при 16 кГц, Transformer из 12 слоёв ширины 768. В AWM L0 — вход в Transformer, L12 — последний скрытый слой, оба до финальной проекции.

## Данные и метрики

Предобучение на LibriSpeech. В таблице 2 статьи на SUPERB для ContentVec указаны PER 0,049 в распознавании фонем, WER 5,7% в ASR и accuracy 0,964 для ключевых слов. У HuBERT в той же таблице PER 0,054 и WER 6,4%. В Figure 3 accuracy распознавания диктора составляет 37,7% против 73,4% у HuBERT-iter. Эти числа относятся к постановкам авторов. [Статья, §§4.2–4.5, таблица 2 и рисунок 3](https://proceedings.mlr.press/v162/qian22b/qian22b.pdf)

## Связи и кого цитирует

Основные связи — [[HuBERT]], wav2vec 2.0, AutoVC и Polyak et al. по речевым единицам для ресинтеза, SUPERB и ZeroSpeech по оценке. [[HuBERT-Soft]] близок по цели выделения содержания, но оптимизирует другой способ представления единиц.

## В AWM

- Веса `weights/contentvec_768_l12/checkpoint_best_legacy_500.pt`, ревизия `0e23fcd188d34e3fcc26df258f6210b736a03006`, SHA256 `f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96`. [Файл весов](https://huggingface.co/innnky/contentvec/resolve/0e23fcd188d34e3fcc26df258f6210b736a03006/checkpoint_best_legacy_500.pt)
- L0 сделал проверяемой общую цель [v] → [z] на 47/48 основах. У L0 и L12 для всех условных операторов 0/48 двухшаговых попаданий на квалифицированных целях. [Отчёт AWM](../../../experiments/runs/2026-11-21_h4-contentvec-continuous-routes/README.md)
