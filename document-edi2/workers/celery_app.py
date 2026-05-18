import os
os.environ["HF_HUB_DISABLE_HTTP2"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from celery import Celery

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "documentor_ai",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_routes={
        "workers.tasks.ocr_worker": {"queue": "ocr"},
        "workers.tasks.embedding_worker": {"queue": "embedding"},
        "workers.tasks.image_worker": {"queue": "image"},
        "workers.tasks.chunking_worker": {"queue": "chunking"},
        "workers.tasks.retrieval_worker": {"queue": "retrieval"},
    },
)
