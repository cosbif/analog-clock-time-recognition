# Датасеты для ML-модуля

В проекте используется гибридный подход: OpenCV ищет циферблат и линии стрелок, а обучаемая модель ролей стрелок помогает отделять часовую, минутную и секундную стрелки.

## TickTockVQA

Основной реальный датасет для обучения:

```bash
cd backend
python scripts/download_ticktockvqa.py
```

Будут скачаны train-shard файлы в:

```text
backend/datasets/ticktockvqa/
```

Обучение на реальных фото:

```bash
cd backend
pip install -r requirements-train.txt
python scripts/train_hand_role_model.py --source ticktock --dataset-dir datasets/ticktockvqa --limit 5000 --max-side 520
```

Результат обучения сохраняется в:

```text
backend/app/ml_models/hand_role_model.json
```

На MacBook обучение может быть долгим, потому что для каждого изображения запускается OpenCV-поиск циферблата и стрелок. Для этого подготовлен Colab notebook:

```text
backend/notebooks/train_clock_model_colab.ipynb
```

## Локальный синтетический датасет

Синтетический датасет оставлен только как быстрый учебный fallback и для проверки секундной стрелки:

```bash
cd backend
python scripts/generate_synthetic_clock_dataset.py --count 600
python scripts/train_hand_role_model.py --source synthetic --dataset-dir datasets/synthetic_clocks
```

## Внешние датасеты

- `https://huggingface.co/datasets/elischwartz/synthetic-watch-faces-dataset`: синтетические часы, 11 000 изображений, метки `hh:mm`, MIT.
- `https://huggingface.co/datasets/jaeha-choi/TickTockVQA`: реальные изображения аналоговых часов, 12 483 изображения, метки времени, train split около 662 MB, полный набор с test split занимает несколько GB.
- `TIME Image Dataset`: синтетический набор на 144 класса, шаг по минутам 5 минут.
