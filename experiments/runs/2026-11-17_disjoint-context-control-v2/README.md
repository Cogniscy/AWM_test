# Source и target в разных WAV и текстовых families

Восемь completed fits: application/composition, четыре режима, width64, seed17, 600 updates. Источник и цель имеют нужные классы, одного диктора, но разные WAV и разные exact-text families. Это устраняет прямое присутствие target-аудио в source-контексте. Наблюдательная пара не является физическим контрфактическим target.

Те же 500 train и 100 validation записи, final test закрыт. Новый readout снова обучен только на train и заморожен. Бюджет 600 вместо 300 updates, другие пары и один seed: сравнение с прошлым within-WAV pilot не изолирует причинный эффект pairing.

Application fixed/variable MSE около 0.00208/0.00205 (точные числа в таблицах); composition 0.002566/0.002433. Predicted-class symbolic baseline 0.001353/0.001548 остаётся сильнее. Все восемь метрик воспроизведены после загрузки checkpoints; pairs NPZ и predictions внешние. Ошибки readout на реальных targets сообщаются отдельно.

Source/target families образуют перекрёстные зависимости; однокластерные bootstrap-интервалы не вычислены. Для подтверждающего вывода нужен независимый блочный/многокластерный дизайн. Source/target нигде не берутся из разных folds; модель не получает целевой класс в conditioning.

Внешние модели: local-data/b1-disjoint-models-v2. Конфиг фиксирует absolute path только как локатор, переносится через CLI model-directory. Commands.txt содержит точные флаги; каталог должен быть новым.
