# Индекс экспериментов

[Готовность результатов к публикации и проверка шумовых повторов](runs/2026-12-26_publication-audit/README.md)

## Состояние и механизм перехода

[6. Относительные движения речевого тракта](runs/2026-12-21_mechanical-moves/README.md) · [Протокол](../openspec/changes/awm-mechanical-moves/design.md) · [Физические эффекты](runs/2026-12-21_mechanical-moves/figures/mechanics.pdf) · [Перенос](runs/2026-12-21_mechanical-moves/figures/transfer.pdf)

[5. Различимость путей и пересчёт опытов 4 и 1б](runs/2026-12-21_path-ambiguity/README.md) · [Протокол](../openspec/changes/awm-path-ambiguity/design.md) · [Граф](runs/2026-12-21_path-ambiguity/figures/graph.pdf) · [Результаты](runs/2026-12-21_path-ambiguity/figures/speech_jepa.pdf)

[4. Достаточность информации о состоянии и механизме перехода](runs/2026-12-21_state-dynamics/README.md) · [Протокол](../openspec/changes/awm-state-dynamics/design.md) · [Подмена исходной позы](runs/2026-12-21_state-dynamics/figures/identity.pdf)

## Правила перехода

[1б. Ретроспективные интервалы по девяти входам](runs/2026-12-21_rules-by-input/README.md)

[3б. LoRA и парная перестановка](runs/2026-12-21_geometry-lora/README.md) · [3а. Геометрия и объём обучения](runs/2026-12-21_geometry/README.md) · [Протокол](../openspec/changes/awm-geometry/design.md)

[2. Дообучение и замена оператора](runs/2026-12-21_peft-transfer/README.md) · [Протокол](../openspec/changes/awm-peft-transfer/design.md)

[1б. Девять входов, 495 обучений, независимая проверка](runs/2026-12-21_rules-transfer/README.md) · [Протокол](../openspec/changes/awm-rules-transfer/design.md)

[Открытый пилот, 420 обучений](runs/2026-12-21_transition-rules/README.md) · [Протокол](../openspec/changes/awm-transition-rules/design.md)

## Индивидуальная реакция и композиция H4

- [H4. Индивидуальная реакция на атомарное движение TCY](plans/H4_ATOMIC_INTERVENTION_RESPONSE.md) · [Изменение OpenSpec](../openspec/changes/h4-atomic-intervention-response/proposal.md)
- [Открытая калибровка доз TCY/LP](runs/2026-11-29_h4-atomic-open-calibration/README.md) · [Стресс-проверка близких пар](runs/2026-11-29_h4-atomic-match-stress/README.md)
- [Независимая квалификация контролей](runs/2026-11-29_h4-atomic-control-qualification/README.md) · [Закрытый тест состава, явных откликов и двух SSL](runs/2026-11-29_h4-atomic-composition/README.md)
- [Явное добавление локальных откликов к ContentVec и HuBERT](runs/2026-11-29_h4-ssl-explicit-response/README.md)

## Измеримость H4, 29 ноября

- [3а. Независимая квалификация считывания ContentVec L0](runs/2026-11-29_contentvec-l0-f2-qualification/README.md) · [Прогноз F2 и положительные контроли](runs/2026-11-29_contentvec-l0-f2-test/README.md)
- [3б. Аудит пяти слоёв Speech-JEPA и закрытая проверка L3](runs/2026-11-29_h4-speech-jepa-layer-audit/README.md)
- [3в. Акустическая проверка стимулов и пилот идентификации гласных](runs/2026-11-29_h4-vowel-identification-pilot/README.md)
- [Диаграмма для 13 представлений и интерпретация C1–C4](runs/2026-11-29_h4-evidence-map/README.md)

## Этапы, завершённые 21 ноября

- [MMS-300M L0 на JD2 и CORPRES](runs/2026-11-22_h4-mms-continuous-routes/README.md).

- [WavLM Large L0/L24 на JD2 и L0 на естественной речи CORPRES](runs/2026-11-22_h4-wavlm-continuous-routes/README.md).

- [Обучение предикторов на CORPRES и перенос на JD2 для HuBERT-Soft, ContentVec и WavJEPA](runs/2026-11-21_corpres-route-transfer/README.md).

- [Общая панель реальных фонем CORPRES для HuBERT-Soft, ContentVec и WavJEPA](runs/2026-11-21_corpres-route-transfer-extraction/README.md).

- [Аудит наблюдаемости до команды и исправленные решения H4 для пяти представлений](runs/2026-11-21_h4-route-observability-audit/README.md).

- [WavJEPA Base L12 на общей панели непрерывных маршрутов JD2](runs/2026-11-21_h4-wavjepa-continuous-routes/README.md). Исходные результаты, решение по реакции уточнено аудитом.

- [Speech-JEPA Base L12 на общей панели непрерывных маршрутов JD2](runs/2026-11-21_h4-speech-jepa-continuous-routes/README.md). Исходные результаты, решение H4 пересмотрено аудитом.

- [ContentVec L0 и L12 на тех же непрерывных маршрутах JD2, сравнение с HuBERT-Soft](runs/2026-11-21_h4-contentvec-continuous-routes/README.md).

- [Закрытый тест H4 HuBERT-Soft на четырёх непрерывных артикуляционных маршрутах](runs/2026-11-21_h4-hubert-continuous-routes/README.md).

- [Артикуляционные маршруты JD2 для всех 1722 направленных пар](runs/2026-11-21_articulatory-routes/README.md).

- [Внутридикторский разброс F0/F1/F2 в CORPRES и диагностика допуска H4](runs/2026-11-21_h4-corpres-tolerance/README.md).

- [Послойное считывание F2 из ContentVec на 1962 одинаковых звуках](runs/2026-11-21_contentvec-f2-layer-scan/README.md).

- [Сравнение семи считывателей F2 на готовых векторах ContentVec L12](runs/2026-11-21_contentvec-f2-readout-comparison/README.md).

- [Итоговый сравнительный анализ ContentVec и HuBERT-Soft](CONTENTVEC_H4_REVIEW.md) · [План доработки измерителя с оценкой трудоёмкости](plans/CONTENTVEC_H4_FOLLOWUP.md).

- [Обучение двух пошаговых сетей ContentVec](runs/2026-11-21_contentvec-hidden-train/README.md) · [Диагностическая оценка на 72 новых основах JD2](runs/2026-11-21_contentvec-hidden-diagnostic/README.md).

- [ContentVec, обучение считывателя F2 на пяти открытых панелях](runs/2026-11-21_contentvec-f2-fit/README.md) · [Независимая квалификация и решение по обоим контрастам](runs/2026-11-21_contentvec-f2-qualification/README.md).

## Этапы, завершённые 19 ноября

- [Закрытый тест F2 v2 на 144 новых основах и 81 одновременная граница по семейству](runs/2026-11-19_h4-f2-v2-test/tables/decision.json) · [Все оценки и границы по маршрутам](runs/2026-11-19_h4-f2-v2-test/tables/requirements.csv).
- [Обучение межшумового измерителя F2 на пяти development-панелях](runs/2026-11-19_h4-f2-transfer/README.md) · [Независимая калибровка F2 v2 и допуск к закрытому тесту](runs/2026-11-19_h4-f2-v2-calibration/README.md).
- [Закрытый тест v1 на 216 основах, условная проверка TCY/u и исходные полосовые условия](runs/2026-11-19_h4-frozen-family-test/README.md).

- [Сравнение двух составов одинаковой длины и независимая квалификация акустических шкал](runs/2026-11-19_h4-qualified-calibration/README.md).
- Считыватели и внешние данные: [резонанс тракта](runs/2026-11-19_h4-f2-fit/README.md), [два отношения спектральных полос](runs/2026-11-19_h4-band-fit/README.md), [обучающий атлас VTL](runs/2026-11-19_h4-atlas-development/README.md).

- [Решение о закрытом тесте HuBERT-Soft по C1–C4](runs/2026-11-19_hubert-decision/README.md).

- [27 обучений HuBERT и тепловая карта ёмкости на скрытых атомах и новом составе](runs/2026-11-19_hubert-capacity/README.md).

- [Скрытые LP и TCY, два порядка нового состава, контроль ошибочной команды](runs/2026-11-19_hubert-rollout/README.md).

- [Квалификация полосовых измерителей на 54 новых основах](runs/2026-11-19_hubert-observer/README.md).

- [Прямое сравнение HuBERT-Soft с исходным центроидом и 24 спектральными полосами на новых основах JD2](runs/2026-11-19_vtl-source-spectrum/README.md).

- [Репликация замороженного прогноза TCY на 99 независимых парах основ и проверка измерения промежуточных состояний](runs/2026-11-19_vtl-tcy-replication/README.md).

- [Формальные цепочки B1 и перенос на удержанные порядки, составы и длины](runs/2026-11-18_formal-b1-transfer/README.md).
- [Калибровка VTL на 24 основах и проверка акустического observer](runs/2026-11-19_vtl-calibration/README.md).
- [Выбор знакового шага TCY](runs/2026-11-19_vtl-tcy-dose-sweep/README.md).
- [Независимая панель TCY и прогноз акустического контраста из исходного эмбеддинга](runs/2026-11-19_vtl-signed-tcy-validation/README.md).

## Выполнено 17 ноября

Следующие завершённые этапы:

- [Interrupted resume и восстановление повреждения](runs/2026-11-17_resume-qa/README.md).
- [Длинные записи до максимума корпуса](runs/2026-11-17_long-utterance-qa/README.md).
- [B1 inventory и независимые speaker/text families](runs/2026-11-17_b1-design-audit/README.md).
- [Broad IPA/feature graph](runs/2026-11-17_feature-graph-audit/README.md).
- [Application, composition и order holdout](runs/2026-11-17_benchmark-path-design/README.md).

Полноразмерное извлечение завершено; итоговые counts и проверка каждого шарда представлены ниже.

## Этапы, завершённые 18 ноября

- [Распределения ошибок двухшаговых моделей](runs/2026-11-18_b1-saved-distributions/README.md).
- [Аудит формальных порядков и разбиений B1](runs/2026-11-18_formal-b1-design/README.md).

| Этап | Статус | Отчёт |
|---|---|---|
| Полное HuBERT-Soft B1 извлечение | completed | [36 839 записей и 1 794 504 средних](runs/2026-11-17_full-b1-extraction/README.md) |
| Повторная проверка всех входов и шардов | completed | [Хеши, counts и ограничения](runs/2026-11-18_full-b1-integrity/README.md) |
| Полные train/validation массивы | completed | [638 851 / 22 604 индивидуальных сегмента](runs/2026-11-18_full-individual-arrays/README.md) |
| CUDA trainer smoke | completed | [Техническая проверка без научных выводов](runs/2026-11-18_cuda-trainer-smoke/README.md) |
| Coupled-noise VTL dataset | completed | [224 состояния, проверенные повторным синтезом](runs/2026-11-17_controlled-vtl-pilot/README.md) |
| Controlled endpoint-only training | completed | [24 fits; отрицательный ABC-перенос и слабый observer](runs/2026-11-17_controlled-vtl-training-v2/README.md) |
| Аддитивная идентифицируемость из составов | completed | [Контрастный oracle и слабый JA-эффект](runs/2026-11-18_vtl-factorization-diagnostic/README.md) |
| Полная development-кривая ёмкости | completed | [72 fits, промежуточные фонемы и train-target collisions](runs/2026-11-18_full-development-capacity/README.md) |
| Контроль depth2 | completed | [Восемь fits с теми же парами и порядками](runs/2026-11-18_full-depth-control/README.md) |

Полноразмерные capacity/depth серии завершены и проверены повторной загрузкой всех 80 checkpoints. Symbolic prototype control остаётся сильным конкурентом. Ни один результат выше не означает принятия C1–C4; H5 отложена, final test закрыт.

## Индивидуальные сегменты и контролируемый генератор

| Этап | Статус | Отчёт |
|---|---|---|
| Независимый development-пул 500/100 | completed | [Дизайн](runs/2026-11-17_strict-pilot-design/README.md), [extraction](runs/2026-11-17_strict-pilot-extraction/README.md), [массивы](runs/2026-11-17_individual-arrays/README.md) |
| 48 fits на individual segments | completed | [Методика, метрики и ограничения](runs/2026-11-17_strict-predictor-pilot/README.md) |
| Source/target в разных WAV | completed | [Восемь дополнительных fits](runs/2026-11-17_disjoint-context-control-v2/README.md) |
| Выходной bottleneck и oracle rank bound | completed | [Допущения и расчёт](runs/2026-11-17_output-rank-diagnostic/README.md) |
| VTL: первичный синтез | completed | [12 состояний](runs/2026-11-17_vtl-feasibility/README.md) |
| VTL: reset-only и чувствительность encoder | completed | [36 повторов](runs/2026-11-17_vtl-repeatability/README.md) |
| VTL: общий seed для Windows-сборки | completed | [24 проверки](runs/2026-11-17_vtl-seed-control/README.md) |

Ни один development-результат выше не обозначает прохождение C1–C4/H4 или H5.

| Этап | Статус | Материалы |
|---|---|---|
| Encoder preflight | completed | [Отчёт](runs/2026-11-17_encoder-preflight/README.md), [измерения](runs/2026-11-17_encoder-preflight/results/summary.json) |
| B1 extraction pilot | completed | [Отчёт](runs/2026-11-17_b1-extraction-pilot-v2/README.md), [итоги](runs/2026-11-17_b1-extraction-pilot-v2/results/summary.json) |
| Предиктор: 18 технических прогонов | completed | [Анализ](runs/2026-11-17_predictor-development-pilot/README.md), [таблицы](runs/2026-11-17_predictor-development-pilot/tables/), [график](runs/2026-11-17_predictor-development-pilot/figures/capacity.svg) |
| Первая попытка extraction | failed | [Причина и исправление](runs/2026-11-17_b1-extraction-pilot/README.md) |

Эти development-прогоны не являются final test и не подтверждают H4.

Порядок будущей работы и условия запуска: [план извлечения, обучения и анализа](plans/EXECUTION_PLAN.md), 17 ноября 2026.

Статус **completed** означает выполненную проверку; **imported** — сохранённый исторический результат; **planned** — только план. Числа разных задач не объединяются в одну таблицу качества predictor.

| Запись | Статус | Что проверено | Основные материалы |
|---|---|---|---|
| [Аудит CORPRES](runs/2026-11-16_corpus-audit/README.md) | completed | Полный архив, уровни разметки, границы, дикторы, метки | [Итоги](runs/2026-11-16_corpus-audit/results/summary.json), [таблицы](runs/2026-11-16_corpus-audit/tables/), [SVG/PDF](runs/2026-11-16_corpus-audit/figures/), [манифест](runs/2026-11-16_corpus-audit/manifest.json) |
| [Проверки репозитория](runs/2026-11-16_repository-checks/README.md) | completed | Контрольные метки, граф, метрики матриц, unittest | [Результат](runs/2026-11-16_repository-checks/results/checks.json), [тесты](runs/2026-11-16_repository-checks/results/unittest.txt), [манифест](runs/2026-11-16_repository-checks/manifest.json) |
| [Восстановление classifier](imported/legacy-classifier-recovery/README.md) | imported | Сохранённая оценка прежних моделей на разных поднаборах | [Метрики](imported/legacy-classifier-recovery/results/metrics.json), [матрицы](imported/legacy-classifier-recovery/results/), [манифест](imported/legacy-classifier-recovery/manifest.json) |
| [Подтверждающая ёмкость и композиции](plans/predictor_capacity.json) | planned | Development-результаты выше; final test и доказательство минимальной ёмкости ещё не выполнены | [OpenSpec proposal](../openspec/changes/compositional-phoneme-benchmark/proposal.md), [задачи](../openspec/changes/compositional-phoneme-benchmark/tasks.md) |

## Как читать запись

Сначала README: вопрос, результат и ограничения. Затем таблицы и рисунки. Для воспроизведения — manifest.json, environment.json и reproduce/. Формат и создание новой записи описаны в [руководстве](README.md).

Актуальная статья использует только явно указанные сохранённые записи. Перед добавлением нового результата обновить этот индекс и проверить хеши.
