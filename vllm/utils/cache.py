# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import UserDict
from collections.abc import Callable, Hashable, Iterator, KeysView, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple, TypeVar, overload

import cachetools

_K = TypeVar("_K", bound=Hashable)
_V = TypeVar("_V")
_T = TypeVar("_T")


class _Sentinel: ...


ALL_PINNED_SENTINEL = _Sentinel()


class _MappingOrderCacheView(UserDict[_K, _V]):
    def __init__(self, data: Mapping[_K, _V], ordered_keys: Mapping[_K, None]):
        super().__init__(data)
        self.ordered_keys = ordered_keys

    def __iter__(self) -> Iterator[_K]:
        return iter(self.ordered_keys)

    def keys(self) -> KeysView[_K]:
        return KeysView(self.ordered_keys)


class CacheInfo(NamedTuple):
    hits: int
    total: int

    @property
    def hit_ratio(self) -> float:
        if self.total == 0:
            return 0

        return self.hits / self.total

    def __sub__(self, other: "CacheInfo"):
        return CacheInfo(
            hits=self.hits - other.hits,
            total=self.total - other.total,
        )


class LRUCache(cachetools.LRUCache[_K, _V]):
    def __init__(self, capacity: float, getsizeof: Callable[[_V], float] | None = None):
        super().__init__(capacity, getsizeof)

        self.pinned_items = set[_K]()
        # Auxiliary insertion-ordered index of unpinned keys, maintained only
        # while `pinned_items` is non-empty so `popitem(remove_pinned=False)`
        # runs in O(1) instead of scanning all pinned entries at the head.
        self._unpinned_order: dict[Any, None] = {}

        self._hits = 0
        self._total = 0
        self._last_info = CacheInfo(hits=0, total=0)

    def __getitem__(self, key: _K, *, update_info: bool = True) -> _V:
        data = self._Cache__data
        order = self._LRUCache__order
        try:
            value = data[key]
            order.move_to_end(key)
            unpinned = self._unpinned_order
            if unpinned and key in unpinned:
                del unpinned[key]
                unpinned[key] = None
        except KeyError:
            value = self.__missing__(key)
            if key in order:
                order.move_to_end(key)
                unpinned = self._unpinned_order
                if unpinned and key not in self.pinned_items:
                    unpinned.pop(key, None)
                    unpinned[key] = None

        if update_info:
            self._hits += 1
            self._total += 1

        return value

    def __setitem__(self, key: _K, value: _V) -> None:
        cachetools.LRUCache.__setitem__(self, key, value)
        if self.pinned_items and key not in self.pinned_items:
            unpinned = self._unpinned_order
            unpinned.pop(key, None)
            unpinned[key] = None

    def __delitem__(self, key: _K) -> None:
        data = self._Cache__data
        value = data[key]
        cachetools.LRUCache.__delitem__(self, key)
        if self.pinned_items and key in self.pinned_items:
            # Todo: add warning to inform that del pinned item
            self._unpin(key)
        elif self._unpinned_order:
            self._unpinned_order.pop(key, None)
        self._on_remove(key, value)

    @property
    def cache(self) -> Mapping[_K, _V]:
        """Return the internal cache dictionary in order (read-only)."""
        return _MappingOrderCacheView(
            self._Cache__data,
            self.order,
        )

    @property
    def order(self) -> Mapping[_K, None]:
        """Return the internal order dictionary (read-only)."""
        return MappingProxyType(self._LRUCache__order)

    @property
    def capacity(self) -> float:
        return self.maxsize

    @property
    def usage(self) -> float:
        if self.maxsize == 0:
            return 0

        return self.currsize / self.maxsize

    def stat(self, *, delta: bool = False) -> CacheInfo:
        """Gets the cumulative number of hits and queries against this cache.

        If `delta=True`, instead gets these statistics
        since the last call that also passed `delta=True`.
        """
        info = CacheInfo(hits=self._hits, total=self._total)

        if delta:
            info_delta = info - self._last_info
            self._last_info = info
            info = info_delta

        return info

    def touch(self, key: _K) -> None:
        if key in self:
            self._LRUCache__order.move_to_end(key)
            unpinned = self._unpinned_order
            if unpinned and key in unpinned:
                del unpinned[key]
                unpinned[key] = None

    @overload
    def peek(self, key: _K, /) -> _V | None: ...

    @overload
    def peek(self, key: _K, /, default: _V | _T) -> _V | _T: ...

    def peek(self, key: _K, /, default: _V | _T | None = None) -> _V | _T | None:
        """Look up a value without copying the cache or updating order or stats."""
        return self._Cache__data.get(key, default)

    @overload
    def get(self, key: _K, /) -> _V | None: ...

    @overload
    def get(self, key: _K, /, default: _V | _T) -> _V | _T: ...

    def get(self, key: _K, /, default: _V | _T | None = None) -> _V | _T | None:
        value: _V | _T | None
        if key in self:
            value = self.__getitem__(key, update_info=False)  # type: ignore[call-arg]

            self._hits += 1
        else:
            value = default

        self._total += 1
        return value

    @overload
    def pop(self, key: _K) -> _V: ...

    @overload
    def pop(self, key: _K, default: _V | _T) -> _V | _T: ...

    def pop(self, key: _K, default: _V | _T | None = None) -> _V | _T | None:
        data = self._Cache__data
        if key not in data:
            return default

        value = data[key]
        cachetools.LRUCache.__delitem__(self, key)
        if self.pinned_items and key in self.pinned_items:
            self._unpin(key)
        elif self._unpinned_order:
            self._unpinned_order.pop(key, None)
        self._on_remove(key, value)
        return value

    def put(self, key: _K, value: _V) -> None:
        self.__setitem__(key, value)

    def put_if_fits(self, key: _K, value: _V) -> bool:
        """Insert `value` if it is not larger than the cache capacity.

        Unlike `put`, this does not raise when a single item exceeds
        `maxsize`. Size is computed once inside the insert path.

        Returns:
            `True` if the item was cached, otherwise `False`.

        """
        try:
            self[key] = value
        except ValueError as e:
            if str(e) != "value too large":
                raise
            return False
        return True

    def pin(self, key: _K) -> None:
        """Pins a key in the cache preventing it from being
        evicted in the LRU order.
        """
        if key not in self:
            raise ValueError(f"Cannot pin key: {key} not in cache.")
        pinned = self.pinned_items
        if key in pinned:
            return
        was_empty = not pinned
        pinned.add(key)
        if was_empty:
            order = self._LRUCache__order
            if len(order) > 1:
                self._unpinned_order = {k: None for k in order if k != key}
        else:
            self._unpinned_order.pop(key, None)

    def _unpin(self, key: _K) -> None:
        """Unpins a key in the cache allowing it to be
        evicted in the LRU order.
        """
        self.pinned_items.remove(key)
        if not self.pinned_items:
            self._unpinned_order.clear()
        elif key in self._Cache__data:
            self._unpinned_order[key] = None

    def _on_remove(self, key: _K, value: _V | None) -> None:
        pass

    def remove_oldest(self, *, remove_pinned: bool = False) -> None:
        if len(self) == 0:
            return

        self.popitem(remove_pinned=remove_pinned)

    def popitem(self, remove_pinned: bool = False):
        """Remove and return the `(key, value)` pair least recently used."""
        if not remove_pinned:
            unpinned = self._unpinned_order
            if unpinned:
                lru_key = next(iter(unpinned))
                del unpinned[lru_key]
            elif self.pinned_items or not self._LRUCache__order:
                raise RuntimeError(
                    "All items are pinned, cannot remove oldest from the cache."
                )
            else:
                lru_key = next(
                    (key for key in self.order if key not in self.pinned_items),
                    ALL_PINNED_SENTINEL,
                )
                if lru_key is ALL_PINNED_SENTINEL:
                    raise RuntimeError(
                        "All items are pinned, cannot remove oldest from the cache."
                    )
        else:
            lru_key = next(iter(self._LRUCache__order))
        value = self._Cache__data[lru_key]
        cachetools.LRUCache.__delitem__(self, lru_key)
        if self.pinned_items and lru_key in self.pinned_items:
            self._unpin(lru_key)
        elif self._unpinned_order:
            self._unpinned_order.pop(lru_key, None)
        self._on_remove(lru_key, value)
        return (lru_key, value)

    def clear(self) -> None:
        order = self._LRUCache__order
        data = self._Cache__data
        if data:
            items = [(k, data[k]) for k in order]
            cachetools.LRUCache.clear(self)
            self.pinned_items.clear()
            self._unpinned_order.clear()
            on_remove = self._on_remove
            for k, v in items:
                on_remove(k, v)
        else:
            self.pinned_items.clear()
            self._unpinned_order.clear()

        self._hits = 0
        self._total = 0
        self._last_info = CacheInfo(hits=0, total=0)
