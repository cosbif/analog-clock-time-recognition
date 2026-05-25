# Определение времени по аналоговым часам

Учебное fullstack-приложение для распознавания времени на изображении аналоговых наручных часов. Пользователь регистрируется, входит в аккаунт, загружает фото или делает снимок с камеры MacBook, получает результат в формате `HH:MM` или `HH:MM:SS`, если на часах видна секундная стрелка, и видит свою историю распознаваний.

## Технологии

- Backend: Python 3.11, FastAPI
- Frontend: React, Vite, React Router, обычный CSS
- База данных: PostgreSQL
- ORM: SQLAlchemy
- Миграции: Alembic
- Авторизация: JWT
- ML/CV-модуль: OpenCV, NumPy, обучаемая JSON-модель ролей стрелок
- Контейнеризация: Docker, docker-compose

## Архитектура

```text
backend/
  app/
    main.py
    config.py
    database.py
    models.py
    schemas.py
    auth.py
    dependencies.py
    routers/
      auth.py
      recognition.py
    services/
      image_service.py
      clock_recognition.py
    uploads/
  alembic/
  tests/
frontend/
  src/
    api/
    components/
    pages/
docker-compose.yml
.env.example
```

Backend отвечает за авторизацию, хранение пользователей, загрузку изображений, запуск OpenCV-алгоритма и историю распознаваний. Frontend предоставляет страницы регистрации, входа, распознавания и истории. PostgreSQL хранит пользователей и записи распознаваний.

## ML/CV-модуль

Модуль `backend/app/services/clock_recognition.py` использует гибридный подход OpenCV + лёгкая обучаемая модель:

1. Загружает изображение и уменьшает слишком большие файлы.
2. Переводит изображение в grayscale.
3. Ищет циферблат через `HoughCircles`, а затем через контуры.
4. Ищет линии стрелок через `HoughLinesP`.
5. Отбирает линии, проходящие рядом с центром циферблата.
6. Группирует похожие направления стрелок.
7. Для каждой найденной линии считает признаки: относительную длину, толщину, красный цвет и силу линии.
8. Использует модель `backend/app/ml_models/hand_role_model.json`, обученную на синтетическом датасете, чтобы оценить роли `hour`, `minute`, `second`.
9. Перебирает допустимые назначения стрелок и выбирает вариант, где часовая стрелка согласована с минутной.
10. Если третья стрелка уверенно похожа на секундную, возвращает `HH:MM:SS`; иначе возвращает `HH:MM`.

Алгоритм не возвращает случайное время. Если стрелки не удалось найти или разделить, API вернёт ошибку `Не удалось определить время на изображении`.

## Датасет и обучение

В проект добавлена поддержка реального датасета TickTockVQA и Colab-обучения классификатора ролей стрелок.

Скачать реальный train split TickTockVQA:

```bash
cd backend
pip install -r requirements-train.txt
python scripts/download_ticktockvqa.py
```

Обучить модель на реальных фото:

```bash
cd backend
python scripts/train_hand_role_model.py --source ticktock --dataset-dir datasets/ticktockvqa --limit 5000 --max-side 520
```

Обученная модель сохраняется в:

```text
backend/app/ml_models/hand_role_model.json
```

Если MacBook долго обрабатывает реальные фото, используй готовый notebook:

```text
backend/notebooks/train_clock_model_colab.ipynb
```

Синтетический генератор оставлен как быстрый fallback и для проверки секундной стрелки:

```bash
cd backend
python scripts/generate_synthetic_clock_dataset.py --count 600
python scripts/train_hand_role_model.py --source synthetic --dataset-dir datasets/synthetic_clocks
```

Дополнительные сведения о датасетах находятся в `backend/datasets/README.md`.

## Запуск через Docker

```bash
docker compose up --build
```

После запуска:

- Frontend: http://localhost:5173
- Backend: http://localhost:8000
- Swagger: http://localhost:8000/docs
- PostgreSQL: localhost:5432

Для остановки:

```bash
docker compose down
```

Для удаления данных PostgreSQL:

```bash
docker compose down -v
```

## Запуск backend отдельно

Нужен PostgreSQL с базой `clock_db`, пользователем `clock_user` и паролем `clock_password`.

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env
```

Если backend запускается не в Docker, в `backend/.env` нужно заменить хост БД `db` на `localhost`:

```text
DATABASE_URL=postgresql+psycopg2://clock_user:clock_password@localhost:5432/clock_db
```

Затем применить миграции и запустить сервер:

```bash
alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Запуск frontend отдельно

```bash
cd frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev -- --host 0.0.0.0
```

Frontend будет доступен на http://localhost:5173.

## API

### Авторизация

`POST /api/auth/register`

```json
{
  "username": "student",
  "email": "student@example.com",
  "password": "secret123"
}
```

`POST /api/auth/login`

```json
{
  "email": "student@example.com",
  "password": "secret123"
}
```

Ответ:

```json
{
  "access_token": "jwt-token",
  "token_type": "bearer"
}
```

`GET /api/auth/me`

Возвращает текущего пользователя. Требует заголовок:

```text
Authorization: Bearer jwt-token
```

### Распознавание

`POST /api/recognition/upload`

Принимает `multipart/form-data` с полем `file`.

`POST /api/recognition/camera`

Принимает `multipart/form-data` с полем `file`, которое frontend создаёт из кадра камеры.

Ответ:

```json
{
  "id": 1,
  "predicted_time": "10:25:15",
  "created_at": "2026-05-12T12:00:00",
  "image_url": "/uploads/example.jpg"
}
```

`GET /api/recognition/history`

Возвращает историю только текущего пользователя.

`GET /api/recognition/{id}`

Возвращает одну запись, если она принадлежит текущему пользователю.

`DELETE /api/recognition/{id}`

Удаляет запись и сохранённое изображение.

## Структура базы данных

### users

| Поле | Тип | Описание |
| --- | --- | --- |
| id | integer | Первичный ключ |
| username | varchar(64) | Уникальное имя пользователя |
| email | varchar(255) | Уникальный email |
| hashed_password | varchar(255) | Хеш пароля |
| created_at | timestamp | Дата регистрации |

### recognitions

| Поле | Тип | Описание |
| --- | --- | --- |
| id | integer | Первичный ключ |
| user_id | integer | Внешний ключ на users.id |
| image_path | varchar(512) | URL сохранённого изображения |
| predicted_time | varchar(8) | Результат `HH:MM` или `HH:MM:SS` |
| created_at | timestamp | Дата распознавания |

Один пользователь имеет много записей истории. Каждая запись принадлежит одному пользователю.

## Тесты

```bash
cd backend
pytest
```

Тесты проверяют хеширование пароля, форматирование времени, отказ на невалидном изображении, отклонение изображения без часов и распознавание локальных тестовых изображений.

## Обработка ошибок

Backend возвращает понятные ошибки:

- `Пользователь не авторизован`
- `Неверный email или пароль`
- `Файл не является изображением`
- `Изображение не загружено`
- `Не удалось определить время на изображении`
- `Запись истории не найдена`

## Ограничения алгоритма

- Не определяется AM/PM, поэтому результат имеет 12-часовой формат.
- Секунды выводятся только если третья стрелка выделена достаточно уверенно.
- Лучше работают изображения, где часы находятся близко к камере.
- Стрелки должны быть хорошо видны и контрастны относительно циферблата.
- Сильные блики, размытие, нестандартные циферблаты и частично закрытые стрелки могут привести к ошибке.
- Если часовая и минутная стрелки почти совпадают, алгоритм может отказаться от распознавания.

## Идеи для улучшения

- Добавить ручную коррекцию результата пользователем.
- Сохранять уверенность алгоритма и диагностические изображения.
- Улучшить сегментацию стрелок для часов с низким контрастом.
- Заменить лёгкую модель ролей стрелок на нейросетевой детектор стрелок.
- Поддержать 24-часовую интерпретацию через пользовательский выбор AM/PM.
