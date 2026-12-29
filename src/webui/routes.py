"""WebUI API 路由"""

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from src.common.logger import get_logger
from src.webui.core import (
    check_auth_rate_limit,
    clear_auth_cookie,
    get_rate_limiter,
    get_token_manager,
    set_auth_cookie,
)
from src.webui.dependencies import require_auth, verify_token_optional
from src.webui.routers.avatar import router as avatar_router
from src.webui.routers.bot_accounts import router as bot_accounts_router
from src.webui.routers.chat_memory import router as chat_memory_router
from src.webui.routers.config import router as config_router
from src.webui.routers.data_transfer import router as data_transfer_router
from src.webui.routers.emoji import router as emoji_router
from src.webui.routers.files import router as files_router
from src.webui.routers.model import router as model_router
from src.webui.routers.plugin import router as plugin_router
from src.webui.routers.reasoning_process import router as reasoning_process_router
from src.webui.routers.statistics import router as statistics_router
from src.webui.routers.system import router as system_router
from src.webui.routers.user_emoji import router as user_emoji_router
from src.webui.routers.websocket.auth import router as ws_auth_router
from src.webui.routers.websocket.unified import router as unified_ws_router

logger = get_logger("webui.api")

# 创建路由器
router = APIRouter(prefix="/api/webui", tags=["WebUI"])

# 注册配置管理路由
router.include_router(config_router)
# 注册统计数据路由
router.include_router(statistics_router)
# 注册表情包与账号路由
router.include_router(bot_accounts_router)
router.include_router(emoji_router)
router.include_router(avatar_router)
router.include_router(user_emoji_router)
# 注册插件管理路由
router.include_router(plugin_router)
# 注册系统控制路由
router.include_router(system_router)
router.include_router(files_router)
router.include_router(data_transfer_router)
router.include_router(reasoning_process_router)
# 注册模型列表获取路由
router.include_router(model_router)
# 注册长期记忆管理路由
router.include_router(chat_memory_router)
# 注册 WebSocket 认证路由
router.include_router(ws_auth_router)
# 注册统一 WebSocket 路由
router.include_router(unified_ws_router)


class TokenVerifyRequest(BaseModel):
    """Token 验证请求"""

    token: str = Field(..., description="访问令牌")


class TokenVerifyResponse(BaseModel):
    """Token 验证响应"""

    valid: bool = Field(..., description="Token 是否有效")
    message: str = Field(..., description="验证结果消息")
    token_source: str = Field("custom", description="Token 来源")


class TokenUpdateRequest(BaseModel):
    """Token 更新请求"""

    new_token: str = Field(..., description="新的访问令牌", min_length=10)


class TokenUpdateResponse(BaseModel):
    """Token 更新响应"""

    success: bool = Field(..., description="是否更新成功")
    message: str = Field(..., description="更新结果消息")


class TokenRegenerateResponse(BaseModel):
    """Token 重新生成响应"""

    success: bool = Field(..., description="是否生成成功")
    token: str = Field(..., description="新生成的令牌")
    message: str = Field(..., description="生成结果消息")


@router.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy", "service": "MaiBot WebUI"}


@router.post("/auth/verify", response_model=TokenVerifyResponse)
async def verify_token(
    request_body: TokenVerifyRequest,
    request: Request,
    response: Response,
    _rate_limit: None = Depends(check_auth_rate_limit),
):
    """验证访问令牌，验证成功后设置 HttpOnly Cookie。"""
    try:
        token_manager = get_token_manager()
        rate_limiter = get_rate_limiter()

        is_valid = token_manager.verify_token(request_body.token)

        if is_valid:
            rate_limiter.reset_failures(request)
            set_auth_cookie(response, request_body.token, request)
            token_source = token_manager.get_token_source()
            return TokenVerifyResponse(
                valid=True,
                message="Token 验证成功",
                token_source=token_source,
            )
        else:
            blocked, remaining = rate_limiter.record_failed_attempt(
                request,
                max_failures=5,
                window_seconds=300,
                block_duration=600,
            )

            if blocked:
                raise HTTPException(status_code=429, detail="认证失败次数过多，您的 IP 已被临时封禁 10 分钟")

            message = "Token 无效或已过期"
            if remaining <= 2:
                message += f"（剩余 {remaining} 次尝试机会）"

            return TokenVerifyResponse(valid=False, message=message)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Token 验证失败: {e}")
        raise HTTPException(status_code=500, detail="Token 验证失败") from e


@router.post("/auth/logout")
async def logout(response: Response):
    """登出并清除认证 Cookie。"""
    clear_auth_cookie(response)
    return {"success": True, "message": "已成功登出"}


@router.get("/auth/check")
async def check_auth_status(
    authenticated: bool = Depends(verify_token_optional),
):
    """检查当前认证状态（用于前端判断是否已登录）。"""
    try:
        logger.debug(f"检查认证状态，结果: {authenticated}")
        if not authenticated:
            return {"authenticated": False}

        token_source = get_token_manager().get_token_source()
        return {
            "authenticated": True,
            "token_source": token_source,
        }
    except Exception as e:
        logger.error(f"认证检查失败: {e}", exc_info=True)
        return {"authenticated": False}


@router.post("/auth/update", response_model=TokenUpdateResponse, dependencies=[Depends(require_auth)])
async def update_token(
    request: TokenUpdateRequest,
    response: Response,
):
    """更新访问令牌（需要当前有效的 token）。"""
    try:
        token_manager = get_token_manager()
        success, message = token_manager.update_token(request.new_token)
        if success:
            clear_auth_cookie(response)
        return TokenUpdateResponse(success=success, message=message)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Token 更新失败: {e}")
        raise HTTPException(status_code=500, detail="Token 更新失败") from e


@router.post("/auth/regenerate", response_model=TokenRegenerateResponse, dependencies=[Depends(require_auth)])
async def regenerate_token(
    response: Response,
):
    """重新生成访问令牌（需要当前有效的 token）。"""
    try:
        token_manager = get_token_manager()
        new_token = token_manager.regenerate_token()
        clear_auth_cookie(response)
        return TokenRegenerateResponse(success=True, token=new_token, message="Token 已重新生成")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Token 重新生成失败: {e}")
        raise HTTPException(status_code=500, detail="Token 重新生成失败") from e
