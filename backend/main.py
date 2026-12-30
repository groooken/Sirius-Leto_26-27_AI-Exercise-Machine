import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import models
from database import engine, SessionLocal
from routers import users, workouts
from cv_processor import WorkoutSessionProcessor

# Создаем таблицы в БД, если их еще нет
models.Base.metadata.create_all(bind=engine)

# Автоматически заполняем справочник упражнений при первом запуске
def init_exercises():
    db = SessionLocal()
    try:
        if db.query(models.Exercise).count() == 0:
            default_exercises = [
                models.Exercise(
                    title="Приседания",
                    description="Базовое упражнение для ног и ягодиц. Контроль глубины приседа (угол в колене ~90°) и прямой спины."
                ),
                models.Exercise(
                    title="Отжимания",
                    description="Базовое упражнение для груди, плеч и трицепса. Контроль сгибания рук в локтях и ровного положения корпуса."
                ),
                models.Exercise(
                    title="Планка",
                    description="Статическое упражнение на мышцы кора. Контроль прямой линии от плеч до пяток без прогиба в пояснице."
                ),
            ]
            db.add_all(default_exercises)
            db.commit()
    finally:
        db.close()

init_exercises()

app = FastAPI(
    title="ИИ-Тренер API",
    description="Бэкенд для проекта Сириус.Лето 2026–2027",
    version="0.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(users.router)
app.include_router(workouts.router)

@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Сервер ИИ-Тренера успешно запущен! WebSocket доступен по адресу /ws/train"
    }

@app.websocket("/ws/train")
async def websocket_train(websocket: WebSocket, exercise: str = "squat"):
    """
    Потоковый анализ техники тренировки в реальном времени.
    Фронтенд подключается к ws://.../ws/train?exercise=squat (или pushup, plank)
    и отправляет кадры в формате JSON {"frame": "data:image/jpeg;base64,..."}
    или просто строкой base64.
    """
    await websocket.accept()
    processor = WorkoutSessionProcessor(exercise_key=exercise)
    
    try:
        while True:
            # Ждем очередной кадр от фронтенда
            raw_data = await websocket.receive_text()
            
            # Поддерживаем и чистую строку base64, и JSON {"frame": "...", "exercise": "..."}
            frame_b64 = raw_data
            if raw_data.startswith("{"):
                payload = json.loads(raw_data)
                frame_b64 = payload.get("frame", "")
                # Позволяем фронтенду сменить упражнение на лету без переподключения
                if "exercise" in payload and payload["exercise"] != processor.exercise_key:
                    processor.close()
                    processor = WorkoutSessionProcessor(exercise_key=payload["exercise"])

            if not frame_b64:
                await websocket.send_json({"error": "Пустой кадр"})
                continue

            # Прогоняем кадр через нейросеть и методику Максима
            result = processor.process_base64_frame(frame_b64)
            await websocket.send_json(result)

    except WebSocketDisconnect:
        print(f"Клиент отключился от тренировки ({processor.exercise_key})")
    except Exception as e:
        print(f"Ошибка в WebSocket: {e}")
    finally:
        processor.close()
