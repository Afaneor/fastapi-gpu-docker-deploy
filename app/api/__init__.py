from api.example.example import ml_router
from fastapi import APIRouter

router = APIRouter()
router.include_router(ml_router, prefix="/api/ml")


__all__ = ["router"]
