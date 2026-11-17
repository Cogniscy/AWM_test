# P0: encoder и ресурсы

Проверены RTX 3070 Ti 8 ГБ, CUDA 12.8, PyTorch/torchaudio 2.8.0 и публичный HuBERT-Soft v0.1. Ссылка и полный SHA256 — в results/summary.json. Совпадение имени с историческим checkpoint не доказывает идентичность весов магистерской.

Выполнен настоящий GPU inference ata1101, получены конечные 181×256 векторов. Старый fixture L2-нормирован, новые raw-векторы имеют среднюю норму около 6,60. После нормировки max abs ≈0,000778 и MSE ≈1,59e-8. Это близость на одном примере, не точное побитовое или полное историческое воспроизведение. Веса старых classifier отсутствуют в ожидаемой папке; их inference не выполнялся.

Повторение из корня: `$env:PYTHONPATH='src'; .\.venv-awm\Scripts\python.exe scripts/capture_encoder_preflight.py --run experiments/runs/<new-run-id>`. Создать окружение по requirements-gpu.txt; взять checkpoint по URL из summary и проверить SHA256. Скрипт требует новый каталог результата; --refresh допускается только при осознанной перерегистрации. Окружение и снимок исходников сохранены. До inference полный checkpoint загружается с weights_only=True, encoder заморожен и в eval.
