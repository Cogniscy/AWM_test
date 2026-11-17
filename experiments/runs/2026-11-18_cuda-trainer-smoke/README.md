# Техническая проверка CUDA trainer

Завершены два двухшаговых fit: application/composition, fixed path, width16/depth2/seed17 на малом strict development-пуле. Readout обучен 600 updates только на train и затем заморожен. Проверены CUDA tensors, backpropagation, сохранение checkpoints и расчёт конечных метрик. Два optimizer update намеренно недостаточны для научного сравнения: числа в results/summary.json — только техническая диагностика.

Массивы: local-data/b1-strict-arrays; checkpoints: local-data/cuda-trainer-smoke-models. Регистрационный snapshot сделан после добавления диагностики промежуточной фонемы; smoke проверял только конечные метрики. Точное побайтовое воспроизведение раннего двухшагового smoke по этому snapshot не заявляется. Промежуточная диагностика дополнительно проверяется тестом всех допустимых symbolic paths и полноразмерными development fits, исходник которых сохраняется отдельно.

Final test не использован, выводов о минимальном размере или C1–C4 нет. Повторять в новых run/model-каталогах с commands.txt.
