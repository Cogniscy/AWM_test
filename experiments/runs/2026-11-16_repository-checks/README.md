# Лёгкие проверки восстановленного репозитория

Статус: completed после выполнения команд в manifest.json. Веса encoder и classifier не загружаются.

Проверяются согласованность объявленных рёбер графа, воспроизведение 181 тройки меток контрольного WAV и исторической сетки, число средних сегментов, арифметика сохранённых confusion matrices и имеющиеся unittest. Совпадение меток не доказывает повторное извлечение embeddings или качество нового predictor.

## Повторение

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
uv run --no-project --python 3.13 --with numpy==2.3.5 python -m unittest discover -s tests -v
uv run --no-project --python 3.13 --with numpy==2.3.5 python scripts/repository_checks.py
```

Точный снимок использованного кода лежит в reproduce/source. Для воспроизведения создать checkout commit из manifest.json и скопировать поверх него содержимое reproduce/source, сохранив структуру каталогов. Контрольные данные берутся из этого checkout. Не подменять версию текущей веткой.

[Первичный обзор репозитория](results/original_repository_review.html) описывает исходный commit до организации исследования; его фраза о неизменённом клоне относится к тому срезу. Ссылки адаптированы к текущему расположению отчётов.
