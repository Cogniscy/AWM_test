---
aliases: [MMS-300M, facebook/mms-300m]
tags: [ssl, speech, multilingual, awm]
year: 2023
authors: [Vineel Pratap, Andros Tjandra, Bowen Shi, Paden Tomasello, Arun Babu, Sayani Kundu, Ali Elkahky, Zhaoheng Ni, Apoorv Vyas, Maryam Fazel-Zarandi, Alexei Baevski, Yossi Adi, Xiaohui Zhang, Wei-Ning Hsu, Alexis Conneau, Michael Auli]
---

# MMS-300M

**Scaling Speech Technology to 1,000+ Languages**, Pratap и соавторы. [[MMS-300M.pdf|Статья PDF]] · [Базовые веса](https://huggingface.co/facebook/mms-300m)

## Архитектура и обучение

Многоязычное предобучение на задаче wav2vec 2.0, около 500 тысяч часов аудио и более 1 400 языков. Вход 16 кГц, семь свёрточных слоёв, шаг 20 мс, поле 25 мс. Transformer имеет 24 слоя ширины 1024. Базовый релиз отделён от адаптированных моделей распознавания речи. Связи — wav2vec 2.0, XLS-R, [[WavLM]] как речевой SSL с близкой временной сеткой. [Авторы MMS](https://arxiv.org/abs/2305.13516)

Pollio San Pedro и соавторы измерили линейное считывание электромагнитной артикуляографии финско-русских билингвов. MMS-300M дал среднюю корреляцию 0,689 по дикторам, каналам и слоям, XLSR-53 дал 0,620. Максимум MMS наблюдался в средних слоях. Эти числа характеризуют считывание артикуляции из записей. [Статья об артикуляции](https://arxiv.org/abs/2606.31527)

## В AWM

Использована ревизия 4ee317ce793c53dbc041fc4376c7558292dd38dc. Среди L0/L8/L12/L16/L24 выбран L0 по пригодности целей на калибровке. На оценочной панели все условные MLP дали 0/48 композиций на трёх пригодных семьях. На CORPRES точность считывания настоящих фонем составила 63,23%, двухшаговая точность 44,49%. [Отчёт AWM](../../../experiments/runs/2026-11-22_h4-mms-continuous-routes/README.md)
