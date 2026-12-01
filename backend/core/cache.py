"""Thread-safe TTL computation cache with dataset-level invalidation."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple


class ComputeCache:
    """In-memory TTL cache partitioned by dataset_id for expensive analytics queries."""

    def __init__(self, default_ttl_seconds: int = 300, max_entries: int = 512) -> None:
        self._ttl = default_ttl_seconds
        self._max_entries = max_entries
        self._lock = threading.RLock()
        self._store: Dict[Tuple[Optional[int], str, str], Tuple[float, Any]] = {}

    @staticmethod
    def hash_params(params: Optional[Dict[str, Any]] = None) -> str:
        if not params:
            return "default"
        raw = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def get(
        self, dataset_id: Optional[int], namespace: str, params: Optional[Dict[str, Any]] = None
    ) -> Optional[Any]:
        key = (dataset_id, namespace, self.hash_params(params))
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now > expires_at:
                del self._store[key]
                return None
            return value

    def set(
        self,
        dataset_id: Optional[int],
        namespace: str,
        value: Any,
        params: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        key = (dataset_id, namespace, self.hash_params(params))
        ttl = ttl_seconds if ttl_seconds is not None else self._ttl
        expires_at = time.monotonic() + max(1, ttl)
        with self._lock:
            if len(self._store) >= self._max_entries:
                self._evict_oldest_unlocked()
            self._store[key] = (expires_at, value)

    def get_or_compute(
        self,
        dataset_id: Optional[int],
        namespace: str,
        compute_fn: Callable[[], Any],
        params: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> Any:
        cached = self.get(dataset_id, namespace, params)
        if cached is not None:
            return cached
        result = compute_fn()
        self.set(dataset_id, namespace, result, params=params, ttl_seconds=ttl_seconds)
        return result

    def invalidate_dataset(self, dataset_id: int) -> int:
        """Drop all cached computations for a specific dataset."""
        with self._lock:
            keys = [k for k in self._store if k[0] == dataset_id]
            for k in keys:
                del self._store[k]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def _evict_oldest_unlocked(self) -> None:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._store.items() if now > exp]
        for k in expired:
            del self._store[k]
        if len(self._store) >= self._max_entries:
            oldest_key = min(self._store.items(), key=lambda item: item[1][0])[0]
            del self._store[oldest_key]


compute_cache = ComputeCache()
