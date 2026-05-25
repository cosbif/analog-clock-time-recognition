from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile, status

from app.config import settings


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_upload_dir() -> Path:
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def validate_image_bytes(content: bytes) -> None:
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Изображение не загружено")
    max_size = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Файл слишком большой")
    image_array = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Файл не является изображением")


async def save_upload_file(file: UploadFile) -> tuple[str, Path]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Файл не является изображением")
    content = await file.read()
    validate_image_bytes(content)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        suffix = ".jpg"
    filename = f"{uuid4().hex}{suffix}"
    upload_dir = get_upload_dir()
    destination = upload_dir / filename
    destination.write_bytes(content)
    return f"/uploads/{filename}", destination


def delete_saved_image(image_url: str) -> None:
    if not image_url.startswith("/uploads/"):
        return
    filename = Path(image_url).name
    image_path = get_upload_dir() / filename
    if image_path.exists():
        image_path.unlink()
