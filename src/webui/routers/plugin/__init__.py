from fastapi import APIRouter

from .config_routes import router as config_router
from .icon_routes import router as icon_router
from .management import router as management_router
from .runtime_routes import router as runtime_router
from .webui_extensions import router as webui_extensions_router

router = APIRouter(prefix="/plugins", tags=["插件管理"])
router.include_router(management_router)
router.include_router(icon_router)
router.include_router(config_router)
router.include_router(runtime_router)
router.include_router(webui_extensions_router)

__all__ = ["router"]
