# Development pilot с непересекающимися дикторами и текстами

Из frozen B1 inventory до обучения выбраны seed 17 по 100 train-записей Alexander/Galina/Maria/Petr/Vladimir и 100 validation-записей Mikhail. Предыдущие pilot families не включены; train и validation не пересекаются по диктору и exact-text/metadata-MD5 family. Final test Victoria не использован.

Это поднабор для проверки реализации и настройки, не подтверждающая выборка. Разбиение не гарантирует удаления близких перефразировок. Selection.json и inventory.csv — точные IDs и поля; SHA256 полного source inventory — в results/summary.json.
