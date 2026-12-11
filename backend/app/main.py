
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.database import init_db
from app.routers.research import router as research_router
from app.routers.documents import router as documents_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize application resources during startup."""
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    lifespan=lifespan,
)

app.include_router(research_router)
app.include_router(documents_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to ResearchPilot",
        "status": "running",
    }
