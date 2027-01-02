# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.utils.cache import CacheInfo, LRUCache


class TestLRUCache(LRUCache):
    def _on_remove(self, key, value):
        if not hasattr(self, "_remove_counter"):
            self._remove_counter = 0
        self._remove_counter += 1


def test_lru_cache():
    cache = TestLRUCache(3)
    assert cache.stat() == CacheInfo(hits=0, total=0)
    assert cache.stat(delta=True) == CacheInfo(hits=0, total=0)

    cache.put(1, 1)
    assert len(cache) == 1

    cache.put(1, 1)
    assert len(cache) == 1

    cache.put(2, 2)
    assert len(cache) == 2

    cache.put(3, 3)
    assert len(cache) == 3
    assert set(cache.cache) == {1, 2, 3}

    cache.put(4, 4)
    assert len(cache) == 3
    assert set(cache.cache) == {2, 3, 4}
    assert cache._remove_counter == 1

    assert cache.get(2) == 2
    assert cache.stat() == CacheInfo(hits=1, total=1)
    assert cache.stat(delta=True) == CacheInfo(hits=1, total=1)

    assert cache[2] == 2
    assert cache.stat() == CacheInfo(hits=2, total=2)
    assert cache.stat(delta=True) == CacheInfo(hits=1, total=1)

    cache.put(5, 5)
    assert set(cache.cache) == {2, 4, 5}
    assert cache._remove_counter == 2

    assert cache.pop(5) == 5
    assert len(cache) == 2
    assert set(cache.cache) == {2, 4}
    assert cache._remove_counter == 3

    assert cache.get(-1) is None
    assert cache.stat() == CacheInfo(hits=2, total=3)
    assert cache.stat(delta=True) == CacheInfo(hits=0, total=1)

    cache.pop(10)
    assert len(cache) == 2
    assert set(cache.cache) == {2, 4}
    assert cache._remove_counter == 3

    cache.get(10)
    assert len(cache) == 2
    assert set(cache.cache) == {2, 4}
    assert cache._remove_counter == 3

    cache.put(6, 6)
    assert len(cache) == 3
    assert set(cache.cache) == {2, 4, 6}
    assert 2 in cache
    assert 4 in cache
    assert 6 in cache

    cache.remove_oldest()
    assert len(cache) == 2
    assert set(cache.cache) == {2, 6}
    assert cache._remove_counter == 4

    cache.clear()
    assert len(cache) == 0
    assert cache._remove_counter == 6
    assert cache.stat() == CacheInfo(hits=0, total=0)
    assert cache.stat(delta=True) == CacheInfo(hits=0, total=0)

    cache._remove_counter = 0

    cache[1] = 1
    assert len(cache) == 1

    cache[1] = 1
    assert len(cache) == 1

    cache[2] = 2
    assert len(cache) == 2

    cache[3] = 3
    assert len(cache) == 3
    assert set(cache.cache) == {1, 2, 3}

    cache[4] = 4
    assert len(cache) == 3
    assert set(cache.cache) == {2, 3, 4}
    assert cache._remove_counter == 1
    assert cache[2] == 2

    cache[5] = 5
    assert set(cache.cache) == {2, 4, 5}
    assert cache._remove_counter == 2

    del cache[5]
    assert len(cache) == 2
    assert set(cache.cache) == {2, 4}
    assert cache._remove_counter == 3

    cache.pop(10)
    assert len(cache) == 2
    assert set(cache.cache) == {2, 4}
    assert cache._remove_counter == 3

    cache[6] = 6
    assert len(cache) == 3
    assert set(cache.cache) == {2, 4, 6}
    assert 2 in cache
    assert 4 in cache
    assert 6 in cache


def test_lru_cache_peek_preserves_eviction_order_and_stats():
    cache = LRUCache[str, object | None](2)
    payload = object()
    cache.put("oldest", payload)
    cache.put("newest", None)
    initial_stats = cache.stat()

    assert cache.peek("oldest") is payload
    assert cache.peek("newest", payload) is None
    assert cache.peek("missing") is None
    assert cache.peek("missing", payload) is payload
    assert cache.stat() == initial_stats

    cache.put("replacement", object())
    assert "oldest" not in cache
    assert "newest" in cache


def test_lru_cache_put_if_fits():
    cache = LRUCache[str, int](10, getsizeof=lambda x: x)

    assert cache.put_if_fits("ok", 4) is True
    assert cache["ok"] == 4

    assert cache.put_if_fits("big", 11) is False
    assert "big" not in cache

    with pytest.raises(ValueError, match="value too large"):
        cache.put("big", 11)


def test_lru_cache_pinned_eviction_order_and_lifecycle():
    removed: list[tuple[str, int]] = []

    class TrackingLRUCache(LRUCache[str, int]):
        def _on_remove(self, key: str, value: int | None) -> None:
            assert value is not None
            removed.append((key, value))

    cache = TrackingLRUCache(capacity=5)
    for k, v in [("a", 1), ("b", 2), ("c", 3), ("d", 4)]:
        cache.put(k, v)

    # Pin the oldest two entries (including idempotent re-pin).
    cache.pin("a")
    cache.pin("a")
    cache.pin("b")

    # Accessing and touching unpinned entries updates eviction order.
    assert cache.get("c") == 3
    cache.touch("d")
    assert list(cache.cache) == ["a", "b", "c", "d"]

    # Inserting beyond capacity evicts the oldest unpinned entry ("c").
    cache.put("e", 5)
    cache.put("f", 6)
    assert removed == [("c", 3)]
    assert list(cache.cache) == ["a", "b", "d", "e", "f"]

    # Updating an unpinned entry moves it to the most-recent position.
    cache["d"] = 40
    cache.put("g", 7)
    assert removed == [("c", 3), ("e", 5)]
    assert list(cache.cache) == ["a", "b", "f", "d", "g"]

    # Removing pinned entries one by one preserves unpinned eviction order.
    del cache["a"]
    assert cache.pinned_items == {"b"}
    assert cache.pop("b") == 2
    assert cache.pinned_items == set()
    cache.put("h", 8)
    cache.put("i", 9)
    cache.put("j", 10)
    assert removed[-1] == ("f", 6)
    assert list(cache.cache) == ["d", "g", "h", "i", "j"]

    # Re-entering pinned mode after becoming empty works identically.
    cache.pin("d")
    cache.put("k", 11)
    assert removed[-1] == ("g", 7)
    assert list(cache.cache) == ["d", "h", "i", "j", "k"]

    # When every remaining entry is pinned, eviction raises RuntimeError,
    # while remove_pinned=True pops the oldest pinned entry and preserves
    # unpinned tracking for the remaining unpinned entries.
    cache.pin("h")
    cache.pin("i")
    cache.pin("j")
    cache.pin("k")
    with pytest.raises(RuntimeError, match="All items are pinned"):
        cache.put("m", 12)
    assert cache.popitem(remove_pinned=True) == ("d", 40)
    assert cache.pinned_items == {"h", "i", "j", "k"}
    cache.put("m", 12)
    assert "h" in cache and "m" in cache

    # Inserting an unpinned key when all existing items are pinned must track
    # the new unpinned key for eviction.
    del cache["h"]
    del cache["i"]
    del cache["j"]
    del cache["k"]
    del cache["m"]
    cache.put("x", 1)
    cache.pin("x")
    cache.put("y", 2)
    cache.put("z", 3)
    cache.put("w", 4)
    cache.put("v", 5)
    cache.put("u", 6)
    assert "x" in cache and "y" not in cache and "u" in cache

    # clear() invokes _on_remove in LRU order and resets stats.
    before_clear = len(removed)
    cache.clear()
    assert removed[before_clear:] == [
        ("x", 1),
        ("z", 3),
        ("w", 4),
        ("v", 5),
        ("u", 6),
    ]
    assert len(cache) == 0
    assert cache.pinned_items == set()
    assert cache.stat() == CacheInfo(hits=0, total=0)
    assert cache.stat(delta=True) == CacheInfo(hits=0, total=0)


def test_lru_cache_self_eviction_on_size_growth_and_update():
    removed: list[tuple[str, int]] = []

    class TrackingLRUCache(LRUCache[str, int]):
        def _on_remove(self, key: str, value: int | None) -> None:
            assert value is not None
            removed.append((key, value))

    cache = TrackingLRUCache(capacity=10, getsizeof=lambda v: v)
    cache["a"] = 4
    cache["b"] = 4
    cache.pin("b")

    # Growing "a" to 7 cannot fit alongside pinned "b" (4): evicts old "a",
    # then raises because only pinned "b" remains.
    with pytest.raises(RuntimeError, match="All items are pinned"):
        cache["a"] = 7
    assert list(cache.cache) == ["b"]
    assert removed == [("a", 4)]

    # MutableMapping update/setdefault stay synchronized with pinned items.
    cache["c"] = 3
    cache.pin("c")
    cache.update({"c": 3, "d": 3})
    assert cache.setdefault("e", 2) == 2
    # Eviction during update/setdefault must skip pinned "b" and "c".
    assert "b" in cache and "c" in cache
    assert cache.currsize <= 10


def test_lru_cache_missing_tracks_unpinned_eviction_order() -> None:
    """Keys populated via __missing__ enter _unpinned_order while pinned."""

    class ComputingCache(LRUCache[str, int]):
        def __missing__(self, key: str) -> int:
            val = len(key)
            self[key] = val
            return val

    cache = ComputingCache(3)
    cache["p"] = 1
    cache.pin("p")
    assert cache["alpha"] == 5
    assert cache["beta"] == 4
    # Capacity reached; next insert evicts oldest unpinned key ("alpha").
    cache["gamma"] = 5
    assert "alpha" not in cache
    assert list(cache.order) == ["p", "beta", "gamma"]
    evicted_k, evicted_v = cache.popitem(remove_pinned=False)
    assert (evicted_k, evicted_v) == ("beta", 4)
