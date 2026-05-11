import logging
import os
import shutil
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
from redis import Redis
from rq import Queue
from rq.exceptions import NoSuchJobError
from rq.job import Job

from src.auth import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    create_access_token,
    current_user,
    get_user_store,
)
from src.pipeline import Pipeline
from src.qa import QAEngine
from src.tasks import process_document
from src.users import User

log = logging.getLogger(__name__)

UPLOAD_DIR = Path(os.getenv("DOCBRAIN_UPLOAD_DIR", "data/uploads"))
DB_PATH = Path(os.getenv("DOCBRAIN_DB_PATH", "chroma_db"))
CLASSIFIER_PATH = Path(os.getenv("DOCBRAIN_CLASSIFIER_PATH", "models/classifier.joblib"))
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("DOCBRAIN_QUEUE", "docbrain")
ALLOWED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

app = FastAPI(title="DocBrain API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: Pipeline | None = None
_qa: QAEngine | None = None
_queue: Queue | None = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline(classifier_path=CLASSIFIER_PATH, db_path=DB_PATH)
    return _pipeline


def get_qa() -> QAEngine:
    global _qa
    if _qa is None:
        _qa = QAEngine(retriever=get_pipeline().retriever)
    return _qa


def get_queue() -> Queue:
    global _queue
    if _queue is None:
        _queue = Queue(QUEUE_NAME, connection=Redis.from_url(REDIS_URL))
    return _queue


class RegisterRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(BaseModel):
    username: str
    created_at: str
    is_active: bool


class UploadResponse(BaseModel):
    job_id: str
    file_name: str
    status: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    result: dict | None = None
    error: str | None = None


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    filters: dict | None = None


class SearchHitOut(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: dict


class AskRequest(BaseModel):
    question: str
    k: int = 5
    filters: dict | None = None


class CitationOut(BaseModel):
    chunk_id: str
    text: str
    metadata: dict


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    backend: str


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": get_pipeline().retriever.count()}


@app.post("/auth/register", response_model=UserOut, status_code=201)
def register(req: RegisterRequest):
    try:
        user = get_user_store().create(req.username, req.password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    return UserOut(username=user.username, created_at=user.created_at, is_active=user.is_active)


@app.post("/auth/login", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends()):
    user = get_user_store().verify(form.username, form.password)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(user.username)
    return TokenResponse(access_token=token, expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60)


@app.get("/auth/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return UserOut(username=user.username, created_at=user.created_at, is_active=user.is_active)


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...), user: User = Depends(current_user)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"unsupported type: {suffix}")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_name = f"{uuid.uuid4().hex}{suffix}"
    saved_path = UPLOAD_DIR / saved_name
    with saved_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    job = get_queue().enqueue(process_document, str(saved_path), job_timeout=600)
    log.info("upload by %s: %s -> job %s", user.username, file.filename, job.id)
    return UploadResponse(job_id=job.id, file_name=file.filename, status="queued")


@app.get("/jobs/{job_id}", response_model=JobStatus)
def job_status(job_id: str, user: User = Depends(current_user)):
    try:
        job = Job.fetch(job_id, connection=get_queue().connection)
    except NoSuchJobError:
        raise HTTPException(status_code=404, detail="job not found") from None

    return JobStatus(
        job_id=job_id,
        status=job.get_status(),
        result=job.result if job.is_finished else None,
        error=str(job.exc_info) if job.is_failed else None,
    )


@app.post("/search", response_model=list[SearchHitOut])
def search(req: SearchRequest, user: User = Depends(current_user)):
    hits = get_pipeline().retriever.search(req.query, k=req.k, filters=req.filters)
    return [SearchHitOut(chunk_id=h.chunk_id, text=h.text, score=h.score, metadata=h.metadata) for h in hits]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, user: User = Depends(current_user)):
    ans = get_qa().ask(req.question, k=req.k, filters=req.filters)
    return AskResponse(
        question=ans.question,
        answer=ans.text,
        citations=[CitationOut(chunk_id=c.chunk_id, text=c.text, metadata=c.metadata) for c in ans.citations],
        backend=ans.backend,
    )


@app.get("/stats")
def stats(user: User = Depends(current_user)):
    p = get_pipeline()
    q = get_queue()
    return {
        "indexed_chunks": p.retriever.count(),
        "queued_jobs": len(q),
        "queue_name": QUEUE_NAME,
        "user": user.username,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
