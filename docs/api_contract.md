# API Контракт: Фронтенд ↔ Бэкенд ↔ CV

Единый формат обмена данными для проекта «ИИ-Тренер».

---

## 1. Тренировка в реальном времени (WebSocket)

* **Адрес подключения:** `ws://127.0.0.1:8000/ws/train?exercise=squat`
  * Доступные значения `exercise`: `squat` (приседания), `pushup` (отжимания), `plank` (планка).

### Запрос от Фронтенда (каждый кадр с камеры)
Фронтенд отправляет JSON-строку с кадром в формате Base64 (можно также передать новое значение `exercise` для смены упражнения без переподключения):

```json
{
  "exercise": "squat",
  "frame": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."
}
```

### Ответ от Бэкенда + CV (на каждый кадр)

```json
{
  "exercise": "squat",
  "visible": true,
  "mode": "mediapipe",
  "reps": 5,
  "plank_seconds": 0.0,
  "mistakes_count": 1,
  "feedback": "Отлично!",
  "is_error": false,
  "angles": {
    "knee": 88.4,
    "elbow": 172.1,
    "body_line": 169.5
  },
  "landmarks": [
    { "x": 0.5123, "y": 0.3412, "visibility": 0.99 }
  ]
}
```

* `visible` (`bool`) — видит ли нейросеть человека целиком.
* `mode` (`str`) — режим работы (`mediapipe` или `mock` для сквозного теста без файла весов).
* `reps` (`int`) — количество засчитанных повторений (`squat`, `pushup`).
* `plank_seconds` (`float`) — время удержания правильной техники (`plank`).
* `feedback` (`str`) — подсказка на экран из `config/exercise_rules.json`.
* `is_error` (`bool`) — флаг ошибки техники или выхода из кадра.
* `landmarks` (`list`) — 33 точки скелета (координаты от `0.0` до `1.0`) для отрисовки поверх видео.

---

## 2. REST API (Пользователи и история тренировок)

Базовый URL: `http://127.0.0.1:8000` (интерактивная документация: `/docs`).

### Пользователи (`backend/routers/users.py`)
* **`POST /users/register`** — регистрация.
  * Запрос: `{"username": "ivan", "password": "secret_password"}`
  * Ответ (`201`): `{"id": 1, "username": "ivan"}`
* **`POST /users/login`** — вход в аккаунт.
  * Запрос: `{"username": "ivan", "password": "secret_password"}`

### Упражнения и тренировки (`backend/routers/workouts.py`)
* **`GET /workouts/exercises`** — список упражнений из базы данных.
* **`POST /workouts/`** — сохранение результатов завершенного подхода:
  ```json
  {
    "user_id": 1,
    "exercise_id": 1,
    "reps_count": 15,
    "mistakes_count": 2,
    "ai_advice": "Хороший подход, следи за глубиной приседа."
  }
  ```
* **`GET /workouts/history/{user_id}`** — история тренировок пользователя.
