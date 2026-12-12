from __future__ import annotations

from datetime import datetime

try:
    from celery import Celery
except Exception:  # pragma: no cover - lets the API report queue unavailability cleanly.
    Celery = None

from .config import CELERY_BROKER_URL, CELERY_RESULT_BACKEND
from .database import SessionLocal, TrainingJob, init_db


if Celery is not None:
    celery_app = Celery(
        "grain_analysis",
        broker=CELERY_BROKER_URL,
        backend=CELERY_RESULT_BACKEND,
    )
    celery_app.conf.update(
        task_track_started=True,
        worker_prefetch_multiplier=1,
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
    )
else:
    celery_app = None


def enqueue_fine_tune_job(job_id: str) -> str:
    if celery_app is None:
        raise RuntimeError("Celery is not installed")
    result = run_fine_tune_job.delay(job_id)
    return str(result.id)


if celery_app is not None:

    @celery_app.task(bind=True, name="backend.app.tasks.run_fine_tune_job")
    def run_fine_tune_job(self, job_id: str) -> dict:
        init_db()
        _mark_job_running(job_id, celery_task_id=str(self.request.id))
        params = _job_params(job_id)
        dry_run = bool(params.get("dryRun", params.get("dry_run", True)))

        stages = (
            (10, "dataset", "Собираю утвержденные маски и исходные изображения."),
            (35, "prepare", "Готовлю разбиение на обучающую и проверочную выборки."),
            (65, "train", "Готовлю запуск дообучения."),
            (90, "validate", "Собираю метрики на проверочной выборке."),
        )
        for percent, stage, message in stages:
            _update_job_progress(job_id, percent=percent, stage=stage, message=message)

        if not dry_run:
            result = {
                "dry_run": False,
                "runner": "not_configured",
                "message": "Сценарий реального дообучения пока не подключен.",
            }
            _finish_job(job_id, status="requires_trainer", result=result)
            return result

        result = {
            "dry_run": True,
            "created_model_version": None,
            "message": "Очередь, состояние задачи, параметры и прогресс работают.",
        }
        _finish_job(job_id, status="completed", result=result)
        return result

else:

    class _UnavailableTask:
        def delay(self, job_id: str):
            raise RuntimeError("Celery is not installed")

    run_fine_tune_job = _UnavailableTask()


def _job_params(job_id: str) -> dict:
    with SessionLocal() as session:
        job = session.get(TrainingJob, job_id)
        return dict(job.params or {}) if job else {}


def _mark_job_running(job_id: str, celery_task_id: str) -> None:
    with SessionLocal() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            return
        job.status = "running"
        job.started_at = datetime.utcnow()
        job.celery_task_id = celery_task_id
        job.progress = {"percent": 1, "stage": "starting"}
        job.logs = _append_log(job.logs, "Worker взял задачу обучения в работу.")
        session.commit()


def _update_job_progress(job_id: str, percent: int, stage: str, message: str) -> None:
    with SessionLocal() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            return
        job.progress = {"percent": int(percent), "stage": stage}
        job.logs = _append_log(job.logs, message)
        session.commit()


def _finish_job(job_id: str, status: str, result: dict) -> None:
    with SessionLocal() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            return
        job.status = status
        job.finished_at = datetime.utcnow()
        job.progress = {"percent": 100, "stage": status}
        job.result = result
        job.logs = _append_log(job.logs, result.get("message", "Задача обучения завершена."))
        session.commit()


def mark_job_queue_error(job_id: str, message: str) -> None:
    with SessionLocal() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            return
        job.status = "queued_without_worker"
        job.error = message
        job.logs = _append_log(job.logs, f"Очередь недоступна: {message}")
        session.commit()


def _append_log(logs: list | None, message: str) -> list:
    return list(logs or []) + [{"ts": datetime.utcnow().isoformat(), "message": message}]
