from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, bindparam, create_engine, func, inspect, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from .config import DATABASE_URL


class Base(DeclarativeBase):
    pass


class Deposit(Base):
    __tablename__ = "deposits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    analyses: Mapped[list["Analysis"]] = relationship(back_populates="deposit")


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    deposit_id: Mapped[int] = mapped_column(ForeignKey("deposits.id"), index=True)
    source_name: Mapped[str] = mapped_column(String(512), default="")
    source_hash: Mapped[str] = mapped_column(String(128), default="", index=True)
    segmentation_source: Mapped[str] = mapped_column(String(255), default="")
    prepared_image_url: Mapped[str] = mapped_column(Text, default="")
    raw_mask_url: Mapped[str] = mapped_column(Text, default="")
    current_mask_url: Mapped[str] = mapped_column(Text, default="")
    grain_map_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    grain_labels_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_file_urls: Mapped[list] = mapped_column(JSON, default=list)
    prepared_image_urls: Mapped[list] = mapped_column(JSON, default=list)
    artifact_urls: Mapped[dict] = mapped_column(JSON, default=dict)
    calibration: Mapped[dict] = mapped_column(JSON, default=dict)
    postprocess_settings: Mapped[dict] = mapped_column(JSON, default=dict)
    microns_per_pixel: Mapped[float] = mapped_column(Float, default=0.0)
    min_grain_size_um: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(64), default="ecpn")
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    grain_summary: Mapped[dict] = mapped_column(JSON, default=dict)
    classification: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    deposit: Mapped[Deposit] = relationship(back_populates="analyses")
    grains: Mapped[list["GrainRecord"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")


class GrainRecord(Base):
    __tablename__ = "grains"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    grain_id: Mapped[int] = mapped_column(Integer)
    class_label: Mapped[str] = mapped_column(String(128), default="")
    equivalent_diameter_um: Mapped[float] = mapped_column(Float, default=0.0)
    area_um2: Mapped[float] = mapped_column(Float, default=0.0)
    perimeter_um: Mapped[float] = mapped_column(Float, default=0.0)
    data: Mapped[dict] = mapped_column(JSON, default=dict)

    analysis: Mapped[Analysis] = relationship(back_populates="grains")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), index=True)
    architecture: Mapped[str] = mapped_column(String(255), default="ECPN MLEEP")
    input_type: Mapped[str] = mapped_column(String(64), default="single")
    weights_path: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(64), default="candidate", index=True)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    training_jobs: Mapped[list["TrainingJob"]] = relationship(back_populates="model")


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"), nullable=True, index=True)
    job_type: Mapped[str] = mapped_column(String(64), default="fine_tune")
    status: Mapped[str] = mapped_column(String(64), default="queued", index=True)
    dataset_source: Mapped[str] = mapped_column(String(255), default="approved_analyses")
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    progress: Mapped[dict] = mapped_column(JSON, default=dict)
    logs: Mapped[list] = mapped_column(JSON, default=list)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    celery_task_id: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    model: Mapped[ModelVersion | None] = relationship(back_populates="training_jobs")


_engine_options = {"pool_pre_ping": True}
if DATABASE_URL.startswith("sqlite:"):
    _engine_options["connect_args"] = {"check_same_thread": False}
engine = create_engine(DATABASE_URL, **_engine_options)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
    _ensure_lightweight_migrations()


def _ensure_lightweight_migrations() -> None:
    inspector = inspect(engine)
    if "analyses" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("analyses")}
    with engine.begin() as connection:
        if "source_hash" not in columns:
            connection.execute(text("ALTER TABLE analyses ADD COLUMN source_hash VARCHAR(128) DEFAULT ''"))
            connection.execute(text("CREATE INDEX IF NOT EXISTS ix_analyses_source_hash ON analyses (source_hash)"))
        json_defaults = {
            "source_file_urls": "'[]'",
            "prepared_image_urls": "'[]'",
            "artifact_urls": "'{}'",
            "calibration": "'{}'",
            "postprocess_settings": "'{}'",
        }
        for column_name, default_value in json_defaults.items():
            if column_name not in columns:
                connection.execute(text(f"ALTER TABLE analyses ADD COLUMN {column_name} JSON DEFAULT {default_value}"))


def get_or_create_deposit(session: Session, name: str) -> Deposit:
    normalized = " ".join(name.strip().split())
    if not normalized:
        raise ValueError("Deposit name is required")
    deposit = session.scalar(select(Deposit).where(func.lower(Deposit.name) == normalized.lower()))
    if deposit is not None:
        return deposit

    # PostgreSQL and SQLite both handle another upload creating this deposit
    # between the lookup and the insert without rolling back the analysis.
    insert_deposit = text(
        "INSERT INTO deposits (name, created_at) VALUES (:name, :created_at) ON CONFLICT (name) DO NOTHING"
    ).bindparams(bindparam("created_at", type_=DateTime()))
    session.execute(
        insert_deposit,
        {"name": normalized, "created_at": datetime.now(timezone.utc).replace(tzinfo=None)},
    )
    return session.execute(select(Deposit).where(Deposit.name == normalized)).scalar_one()


def upsert_analysis(session: Session, run_id: str, **values) -> Analysis:
    analysis = session.scalar(select(Analysis).where(Analysis.run_id == run_id))
    if analysis is None:
        analysis = Analysis(run_id=run_id, **values)
        session.add(analysis)
    else:
        for key, value in values.items():
            setattr(analysis, key, value)
    session.flush()
    return analysis


def replace_grains(session: Session, analysis: Analysis, grains: list[dict]) -> None:
    analysis.grains.clear()
    for grain in grains:
        session.add(
            GrainRecord(
                analysis=analysis,
                grain_id=int(grain.get("id", 0)),
                class_label=str(grain.get("size_class", {}).get("label", "")),
                equivalent_diameter_um=float(grain.get("equivalent_diameter_um", 0.0) or 0.0),
                area_um2=float(grain.get("area_um2", 0.0) or 0.0),
                perimeter_um=float(grain.get("perimeter_um", 0.0) or 0.0),
                data=grain,
            )
        )


def clear_database(session: Session) -> dict:
    grains = session.query(GrainRecord).delete()
    analyses = session.query(Analysis).delete()
    deposits = session.query(Deposit).delete()
    session.commit()
    return {
        "deleted_grains": int(grains),
        "deleted_analyses": int(analyses),
        "deleted_deposits": int(deposits),
    }
