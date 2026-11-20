# Проверка весов ContentVec

Официальная ссылка авторов на ContentVec legacy 500 вернула HTTP 404. Получена копия из [innnky/contentvec, ревизия 0e23fcd](https://huggingface.co/innnky/contentvec/tree/0e23fcd), которая описана владельцем как перераспространение исходного checkpoint. Побайтовая идентичность недоступному оригиналу не проверена.

Файл `weights/contentvec_768_l12/checkpoint_best_legacy_500.pt`, SHA256 `f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96`, совпадает с хешем копии на Hugging Face. Загружен через fairseq 0.12.2, Python 3.10.9, PyTorch 2.2.2 и NumPy 1.26.4. Проверена замороженная модель, слой 12, без проекции. Запись `241001-a00-241013-000.wav` дала 24 кадра по 768 чисел. Окружение: `uv venv --python 3.10 .venv-contentvec`, затем `uv --native-tls pip install --python .venv-contentvec/Scripts/python.exe torch==2.2.2 torchaudio==2.2.2 fairseq==0.12.2 numpy==1.26.4`.
