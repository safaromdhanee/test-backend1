from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.db.mongo import connect, disconnect


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await connect()
    except Exception as exc:
        print(f"[WARNING] MongoDB unavailable ({exc}) — /detect still works; /analyze/ needs MongoDB")

    from app.ai.yolo_detector import detector

    model_path = Path(settings.yolo_model_path)
    if model_path.is_file():
        detector.initialize(str(model_path), settings.yolo_confidence)
    else:
        print(
            f"[WARNING] YOLO model not found at {model_path} — "
            "falling back to LLM-only mode (set OPENROUTER_API_KEY)"
        )
    yield
    disconnect()


app = FastAPI(title="AR Inspection Backend", version="1.0.0", lifespan=lifespan)


allow_origins = [o.strip() for o in settings.cors_allow_origins.split(",")] if settings.cors_allow_origins else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins if allow_origins != ["*"] else ["*"],
    allow_credentials=False if allow_origins == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
