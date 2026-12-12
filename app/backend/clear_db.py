from __future__ import annotations

from app.database import SessionLocal, clear_database, init_db


def main() -> None:
    init_db()
    with SessionLocal() as session:
        stats = clear_database(session)
    print(
        "Database cleared: "
        f"{stats['deleted_deposits']} deposits, "
        f"{stats['deleted_analyses']} analyses, "
        f"{stats['deleted_grains']} grains"
    )


if __name__ == "__main__":
    main()
