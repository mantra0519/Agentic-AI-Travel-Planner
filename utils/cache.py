import functools
from collections.abc import Callable
from typing import Any

from cachetools import TTLCache
from cachetools.keys import hashkey


def ttl_cache(maxsize: int = 256, ttl: int = 1800) -> Callable[[Callable], Callable]:
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        cache: TTLCache = TTLCache(maxsize=maxsize, ttl=ttl)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = hashkey(*args, **kwargs)
            if key not in cache:
                cache[key] = func(*args, **kwargs)
            return cache[key]

        return wrapper

    return decorator
