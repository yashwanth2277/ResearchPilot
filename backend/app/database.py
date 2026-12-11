
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings


def enable_sqlite_foreign_keys(engine):
    """Enable foreign-key enforcement on every SQLite connection."""
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def set_sqlite_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


connect_args = {}

if settings.database_url.startswith("sqlite"):
    connect_args = {"check_same_thread": False}


engine = create_engine(
    settings.database_url,
    connect_args=connect_args,
)

enable_sqlite_foreign_keys(engine)


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def init_db():
    from app import models
    from sqlalchemy import inspect, text

    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)

    if "research_runs" in inspector.get_table_names():
        columns = {
            column["name"]
            for column in inspector.get_columns("research_runs")
        }

        with engine.begin() as connection:
            if "answer" not in columns:
                connection.execute(
                    text("ALTER TABLE research_runs ADD COLUMN answer TEXT")
                )

            if "sources" not in columns:
                connection.execute(
                    text("ALTER TABLE research_runs ADD COLUMN sources TEXT")
                )

            if "error_message" not in columns:
                connection.execute(
                    text(
                        "ALTER TABLE research_runs "
                        "ADD COLUMN error_message TEXT"
                    )
                )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
