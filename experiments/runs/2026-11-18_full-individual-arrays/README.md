# Полные individual-segment train/validation массивы

Завершено 18 ноября после полного аудита 36 839 шардов. Применены заранее зафиксированные speaker/text-family folds и broad 42-class label map. Train: 20 017 WAV и 638 851 индивидуальный сегмент; validation: 548 WAV и 22 604 сегмента. Пересечение дикторов и exact-text/metadata-MD5 families между folds равно нулю. Final-test embeddings не загружались.

Массивы внешние: local-data/corpres-b1-individual-arrays. Каждый сегмент — L2-нормированное среднее HuBERT-Soft по центрам фреймов в его B1-интервале. Прототипы не используются как обучающие примеры. Сохранены label/speaker/utterance/segment IDs и соседние классы; index.json содержит семейства текстов. SHA256 всех массивов, входных shard-manifest, inventory и feature map доступны через results/summary.json и внешний index.json.

Это наблюдательные произнесения. Разные WAV и семьи source/target в дальнейшем pairing устраняют прямое присутствие target-аудио во входном контексте, но не превращают пары в интервенционные контрфактуалы. Один validation-диктор ограничивает обобщение, а exact-family split не исключает все близкие тексты.

Команда не загружает final-test fold. Для повторения нужен проверенный полный кэш, затем новый output/run; команды и snapshot сохранены. Результаты дальнейшего обучения находятся в отдельных run-папках.
