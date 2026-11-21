---
aliases: [WavLM Large, microsoft/wavlm-large]
tags: [ssl, speech, masked-prediction, awm]
year: 2022
authors: [Sanyuan Chen, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda, Takuya Yoshioka, Xiong Xiao, Jian Wu, Long Zhou, Shuo Ren, Yanmin Qian, Yao Qian, Jian Wu, Michael Zeng, Xiangzhan Yu, Furu Wei]
---

# WavLM Large

**WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing**. Препринт 2021 года, журнальная публикация 2022 года. [[WavLM.pdf|Статья PDF]] · [Оригинальный код](https://github.com/microsoft/unilm/tree/master/wavlm) · [Релиз весов](https://huggingface.co/microsoft/wavlm-large)

## Архитектура и предобучение

Семислойный свёрточный фронтенд с шагом 20 мс и полем 25 мс при 16 кГц, проекция и 24-блочный Transformer ширины 1024. Внимание использует управляемое относительное позиционное смещение. Обучение сочетает маскированное предсказание единиц [[HuBERT]] и восстановление речевых целей на входе с шумом или наложенной речью. Large обучен на 94 тыс. часов LibriLight, GigaSpeech и VoxPopuli.

Авторы сообщают для Large в таблице II SUPERB PER 3,09%, WER 3,51% и SID accuracy 95,25%. Сравнивают с [[HuBERT]], wav2vec 2.0 и более ранними речевыми SSL. В отдельной работе Choi et al. у последнего слоя найдены направления для переноса фонологических контрастов, в том числе по синтезированному сигналу. [Статья Choi et al.](https://aclanthology.org/2026.findings-acl.537/)

## В AWM

Монофоническая ревизия c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c. На общих WAV JD2 проверены выбранный на калибровке L0 и L24 из исследования Choi. Все условные операторы дали 0/48 точных композиций. На L0 аддитивный контроль воспроизводит 48/48 правильных назначений эффекта A у [i] → [u] и [v] → [z]. Подготовка на CORPRES снизила ошибку у всех проверенных операторов L0 на пригодных маршрутах и сохранила 0/48. [Отчёт AWM](../../../experiments/runs/2026-11-22_h4-wavlm-continuous-routes/README.md)
