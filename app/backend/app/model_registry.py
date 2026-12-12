from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import ECPN_MODELS_DIR
from .database import ModelVersion, TrainingJob


DEFAULT_MODEL_DEFINITIONS = (
    {
        "name": "ECPN: одиночный вход",
        "architecture": "ECPN MLEEP",
        "input_type": "single",
        "weights_name": "MLEEP(max-input).pth",
        "status": "active",
        "notes": "Встроенная модель для одиночного изображения и max-merge режима.",
    },
    {
        "name": "ECPN: мультивход 7 изображений",
        "architecture": "ECPN MLEEP",
        "input_type": "multi_7",
        "weights_name": "MLEEP(multi-inputs).pth",
        "status": "active",
        "notes": "Встроенная модель для семи выровненных изображений.",
    },
)


def ensure_default_model_versions(session: Session) -> None:
    for definition in DEFAULT_MODEL_DEFINITIONS:
        weights_path = ECPN_MODELS_DIR / definition["weights_name"]
        same_type_models = session.scalars(
            select(ModelVersion).where(ModelVersion.input_type == definition["input_type"])
        ).all()
        existing = next(
            (
                model
                for model in same_type_models
                if (model.params or {}).get("source") == "builtin"
                or Path(model.weights_path).name == definition["weights_name"]
            ),
            None,
        )
        if existing is not None:
            existing.name = definition["name"]
            existing.architecture = definition["architecture"]
            existing.weights_path = str(weights_path)
            existing.params = {**(existing.params or {}), "source": "builtin"}
            existing.notes = definition["notes"]
            continue
        session.add(
            ModelVersion(
                name=definition["name"],
                architecture=definition["architecture"],
                input_type=definition["input_type"],
                weights_path=str(weights_path),
                status=definition["status"],
                metrics={},
                params={"source": "builtin"},
                notes=definition["notes"],
            )
        )
    session.commit()


def create_training_job(session: Session, payload: dict) -> TrainingJob:
    params = dict(payload.get("params") or {})
    job = TrainingJob(
        id=uuid.uuid4().hex,
        model_id=_optional_int(payload.get("model_id") or payload.get("modelId")),
        job_type=str(payload.get("job_type") or payload.get("jobType") or "fine_tune"),
        status="queued",
        dataset_source=str(payload.get("dataset_source") or payload.get("datasetSource") or "approved_analyses"),
        params=params,
        progress={"percent": 0, "stage": "queued"},
        logs=[_job_log("Задача обучения добавлена в очередь.")],
        result={},
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def activate_model_version(session: Session, model_id: int) -> ModelVersion:
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise ValueError("Model version was not found")

    active_models = session.scalars(
        select(ModelVersion).where(
            ModelVersion.input_type == model.input_type,
            ModelVersion.status == "active",
            ModelVersion.id != model.id,
        )
    ).all()
    for active in active_models:
        active.status = "archived"
    model.status = "active"
    model.updated_at = datetime.utcnow()
    session.commit()
    session.refresh(model)
    return model


def serialize_model_version(model: ModelVersion) -> dict:
    return {
        "id": model.id,
        "name": model.name,
        "architecture": model.architecture,
        "input_type": model.input_type,
        "weights_path": model.weights_path,
        "status": model.status,
        "metrics": model.metrics or {},
        "params": model.params or {},
        "notes": model.notes,
        "created_at": model.created_at.isoformat() if model.created_at else None,
        "updated_at": model.updated_at.isoformat() if model.updated_at else None,
    }


def serialize_training_job(job: TrainingJob) -> dict:
    return {
        "id": job.id,
        "model_id": job.model_id,
        "job_type": job.job_type,
        "status": job.status,
        "dataset_source": job.dataset_source,
        "params": job.params or {},
        "progress": job.progress or {},
        "logs": job.logs or [],
        "result": job.result or {},
        "celery_task_id": job.celery_task_id,
        "error": job.error,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "model": serialize_model_version(job.model) if job.model else None,
    }


def _job_log(message: str) -> dict:
    return {"ts": datetime.utcnow().isoformat(), "message": message}


def _optional_int(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
