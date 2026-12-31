"""Public LEAF result cache. Keys contain only hashes and immutable corpus versions."""

import hashlib
import json

from redis import Redis
from redis.exceptions import RedisError


class PublicCaseCache:
    def __init__(self, settings, client=None) -> None:
        self.ttl = settings.retrieval_cache_ttl_seconds
        self.client = client or Redis.from_url(
            settings.redis_url.get_secret_value(),
            socket_timeout=settings.retrieval_cache_timeout_seconds,
            socket_connect_timeout=settings.retrieval_cache_timeout_seconds,
        )

    def key(self, version, model, query, threshold):
        digest = hashlib.sha256(
            json.dumps([model, query, threshold, "v038.1"], sort_keys=True).encode()
        ).hexdigest()
        return f"awt:feedback-cases:{version}:{digest}"

    def get(self, key):
        try:
            value = self.client.get(key)
            if value is None:
                return None
            data = json.loads(value)
            from app.tutor.tool_schemas import FeedbackCases

            validated = FeedbackCases.model_validate(data)
            if validated.status != "ok":
                return None
            data = validated.model_dump(mode="json")
            return data
        except (RedisError, ValueError, TypeError, AttributeError):
            return None

    def put(self, key, value):
        if value.get("status") != "ok":
            return
        try:
            self.client.set(key, json.dumps(value), ex=self.ttl)
        except RedisError:
            pass

    def close(self):
        self.client.close()
