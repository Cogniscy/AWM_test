# Извлечение для нового individual-segment pilot

Обработаны 600 файлов selection из strict-pilot-design, с тем же checkpoint и B1 center/full-utterance протоколом, что в resume/long QA. Использованы исходные WAV/B1 из подготовленного полного архива; final-test записи не входят в selection. Каждый NPZ и входы имеют SHA256 в results/shards.json.

Внешний кэш: local-data/b1-strict-pilot-cache. Полноразмерный extraction временно прерывался для этой приоритетной выборки и затем возобновлён; завершённые полноразмерные шарды сохранились. Контекстная семантика и строгая политика PCM-границ не менялись.
