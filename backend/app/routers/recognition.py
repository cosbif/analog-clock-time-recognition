from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import get_current_user
from app.models import Recognition, User
from app.schemas import RecognitionDetail, RecognitionRead
from app.services.clock_recognition import ClockRecognitionError, predict_time_from_image
from app.services.image_service import delete_saved_image, save_upload_file


router = APIRouter(prefix="/api/recognition", tags=["recognition"])


def recognition_to_read(recognition: Recognition) -> RecognitionRead:
    return RecognitionRead(
        id=recognition.id,
        predicted_time=recognition.predicted_time,
        created_at=recognition.created_at,
        image_url=recognition.image_path,
    )


def recognition_to_detail(recognition: Recognition) -> RecognitionDetail:
    return RecognitionDetail(
        id=recognition.id,
        user_id=recognition.user_id,
        predicted_time=recognition.predicted_time,
        created_at=recognition.created_at,
        image_url=recognition.image_path,
    )


def get_owned_recognition(recognition_id: int, user: User, db: Session) -> Recognition:
    recognition = db.get(Recognition, recognition_id)
    if recognition is None or recognition.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Запись истории не найдена")
    return recognition


async def process_recognition(file: UploadFile, user: User, db: Session) -> RecognitionRead:
    image_url, image_path = await save_upload_file(file)
    try:
        predicted_time = predict_time_from_image(image_path)
    except ClockRecognitionError as exc:
        delete_saved_image(image_url)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    recognition = Recognition(user_id=user.id, image_path=image_url, predicted_time=predicted_time)
    db.add(recognition)
    db.commit()
    db.refresh(recognition)
    return recognition_to_read(recognition)


@router.post("/upload", response_model=RecognitionRead, status_code=status.HTTP_201_CREATED)
async def upload_image(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RecognitionRead:
    return await process_recognition(file, current_user, db)


@router.post("/camera", response_model=RecognitionRead, status_code=status.HTTP_201_CREATED)
async def camera_image(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RecognitionRead:
    return await process_recognition(file, current_user, db)


@router.get("/history", response_model=list[RecognitionRead])
def history(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[RecognitionRead]:
    recognitions = db.scalars(
        select(Recognition)
        .where(Recognition.user_id == current_user.id)
        .order_by(desc(Recognition.created_at))
    ).all()
    return [recognition_to_read(recognition) for recognition in recognitions]


@router.get("/{recognition_id}", response_model=RecognitionDetail)
def detail(
    recognition_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RecognitionDetail:
    recognition = get_owned_recognition(recognition_id, current_user, db)
    return recognition_to_detail(recognition)


@router.delete("/{recognition_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete(
    recognition_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    recognition = get_owned_recognition(recognition_id, current_user, db)
    image_url = recognition.image_path
    db.delete(recognition)
    db.commit()
    delete_saved_image(image_url)
