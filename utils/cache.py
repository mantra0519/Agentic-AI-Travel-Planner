import functools

from cachetools import TTLCache
from cachetools.keys import hashkey


def ttl_cache(maxsize: int = 256, ttl: int = 1800):
    """TTL-caching decorator for plain functions (place before @tool so LangChain still sees the original signature)."""

    def decorator(func):
        cache = TTLCache(maxsize=maxsize, ttl=ttl)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = hashkey(*args, **kwargs)
            if key in cache:
                return cache[key]
            result = func(*args, **kwargs)
            cache[key] = result
            return result

        return wrapper

    return decorator
