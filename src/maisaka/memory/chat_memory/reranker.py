from __future__ import annotations

import math

import httpx

from src.common.logger import get_logger
from src.config.config import config_manager
from src.config.official_configs import ChatMemoryRerankConfig

logger = get_logger("chat_memory")


class DashScopeReranker:
    def __init__(self, cfg: ChatMemoryRerankConfig) -> None:
        self.cfg = cfg

    def resolve_api_key(self) -> str:
        if key := self.cfg.api_key.strip():
            return key
        providers = config_manager.get_model_config().api_providers
        name = self.cfg.provider_name.strip().casefold()
        matches = (provider for provider in providers if provider.name.strip().casefold() == name)
        fallback = (provider for provider in providers if "dashscope" in provider.base_url.casefold())
        for group in (matches, fallback):
            for provider in group:
                if key := provider.api_key.strip():
                    return key
        return ""

    async def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        if not self.cfg.enabled or not documents:
            return None
        key = self.resolve_api_key()
        if not key:
            logger.debug("聊天记忆精排未配置 API Key")
            return None
        try:
            async with httpx.AsyncClient(timeout=self.cfg.timeout_seconds) as client:
                response = await client.post(
                    self.cfg.endpoint,
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": self.cfg.model,
                        "query": query,
                        "documents": documents,
                        "top_n": len(documents),
                        "return_documents": False,
                    },
                )
                response.raise_for_status()
            return self._scores(response.json(), len(documents))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            logger.warning(f"聊天记忆精排失败: {type(exc).__name__}")
            return None

    @staticmethod
    def _scores(payload: object, count: int) -> list[float]:
        if not isinstance(payload, dict):
            raise ValueError("精排响应必须是对象")
        results = payload.get("results", payload.get("data"))
        if not isinstance(results, list) or not results:
            raise ValueError("精排响应缺少结果")
        scores = [float("-inf")] * count
        for item in results:
            if not isinstance(item, dict):
                raise ValueError("精排结果必须是对象")
            index, score = item.get("index"), item.get("relevance_score")
            if type(index) is not int or not 0 <= index < count:
                raise ValueError("精排结果索引无效")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("精排分数无效")
            scores[index] = float(score)
        return scores
