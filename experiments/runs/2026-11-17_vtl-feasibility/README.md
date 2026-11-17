# H4-P: первый синтез управляемых состояний

Официальный VocalTractLab 2.4 Windows API и JD2.speaker получены с https://vocaltractlab.de/index.php?page=vocaltractlab-download . Zip, DLL, speaker имеют SHA256 в results/summary.json; binaries и исходный полный пакет с лицензией GPL-3.0 остаются local-models/vtl. API/manual включены в пакет, manual сохранён также в источниках статьи.

Получено 12 waveform длительностью 0,5 с: три основы a/i/u и четыре сочетания изменений геометрических LP/TCY. Все конечны и ненулевые, clipping отсутствует. WAV/float samples внешние local-data/vtl-feasibility; управляющие q, RMS и SHA256 сохранены в results/samples.json. Команды ниже; нужен новый каталог/копия конфигурации, готовую запись не перезаписывать.

Это feasibility генератора, не обученный H4 predictor. Геометрические LP/TCY не объявляются русскими фонологическими признаками. Физические ограничения тракта могут связывать параметры; анатомия одна. Повторяемость и наблюдаемость encoder проверяются следующей отдельной серией.
