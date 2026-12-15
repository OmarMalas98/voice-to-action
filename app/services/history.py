import json

from redis.asyncio import Redis

from app.config import HistoryMessage


class History:
    def __init__(self, redis: Redis):
        self.redis = redis

    @staticmethod
    def key(session_id: str) -> str:
        return f"voice:history:{session_id}"

    async def load(self, session_id: str) -> list[dict]:
        values = await self.redis.lrange(self.key(session_id), 0, 5)
        return [HistoryMessage.model_validate_json(value).model_dump() for value in values]

    async def complete(self, session_id: str, user: str, assistant: str):
        messages = [HistoryMessage(role="user", content=user),
                    HistoryMessage(role="assistant", content=assistant)]
        key = self.key(session_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *(json.dumps(message.model_dump(), ensure_ascii=False) for message in messages))
            pipe.ltrim(key, -6, -1)
            pipe.expire(key, 86400)
            await pipe.execute()
