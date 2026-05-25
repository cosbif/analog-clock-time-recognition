# Colab-обучение модели часов

Основной notebook:

```text
backend/notebooks/train_clock_model_colab.ipynb
```

Рекомендуемый порядок:

1. Открыть notebook в Google Colab.
2. Загрузить zip-архив проекта или указать `REPO_URL`, если проект опубликован в GitHub.
3. Выполнить установку зависимостей.
4. Скачать TickTockVQA через `scripts/download_ticktockvqa.py`.
5. Запустить обучение через `scripts/train_hand_role_model.py`.
6. Скачать файл `hand_role_model.json`.
7. Заменить локальный файл:

```text
backend/app/ml_models/hand_role_model.json
```

Датасет и Parquet-зависимости нужны только для обучения. В Docker backend попадает только готовая JSON-модель.
