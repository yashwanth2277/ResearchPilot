
from fastapi import FastAPI

from app.config import settings
from app.database import init_db
from app.routers.research import router as research_router
from app.routers.documents import router as documents_router


app = FastAPI(title=settings.app_name)

init_db()

app.include_router(research_router)
app.include_router(documents_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to ResearchPilot",
        "status": "running",
    }
