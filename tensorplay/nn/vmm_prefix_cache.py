# mypy: allow-untyped-defs
"""Radix-structured shared-prefix manager for :class:`VMMPagedCache`.

The paged cache stores KV pages and can share a prefix explicitly row to row.
This module adds the inference-serving layer on top:

* content-addressed, block-granular prefix nodes keyed by token blocks, so a
  new request automatically attaches every matching leading block without
  copying KV data and computes only its uncached suffix;
* LRU eviction of unreferenced nodes through the cache's page-evictor hook,
  returning physical VMM chunks when the pool is capacity-bound;
* bookkeeping for prefix hit rate, matched tokens, and eviction counts.

A node owns one reference to one page per populated layer.  Active rows hold
their own references through the cache block table, so a node is evictable
only when it is a leaf and every layer reports a reference count of one.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import tensorplay
from tensorplay import Tensor

from .vmm_cache import VMMPagedCache

__all__ = ["VMMPrefixCache"]


class _RadixNode:
    __slots__ = ("parent", "key", "children", "pages", "last_used")

    def __init__(
        self,
        parent: "_RadixNode | None",
        key: tuple[int, ...],
        pages: dict[int, int] | None = None,
    ) -> None:
        self.parent = parent
        self.key = key
        self.children: dict[tuple[int, ...], _RadixNode] = {}
        self.pages: dict[int, int] = {} if pages is None else pages
        self.last_used = 0


class VMMPrefixCache:
    """Automatic block prefix cache built on top of ``VMMPagedCache``.

    Args:
        cache: backing paged KV cache.  Its block size defines the prefix
            matching granularity; full token blocks are registered in the
            radix tree while partial trailing blocks remain private.
    """

    def __init__(self, cache: VMMPagedCache) -> None:
        self.cache = cache
        self.block_size = int(cache.block_size)
        self._root = _RadixNode(None, ())
        self._nodes: set[_RadixNode] = set()
        self._clock = 0
        self.blocks_registered = 0
        self.blocks_evicted = 0
        self.prefix_hits = 0
        self.prefix_tokens_matched = 0
        self.requests = 0
        cache.set_page_evictor(self.evict)
        if hasattr(cache, "register_reset_callback"):
            cache.register_reset_callback(self._on_cache_reset)

    def _on_cache_reset(self) -> None:
        """Drop tracked radix nodes after the backing cache resets its layers."""
        for node in self._nodes:
            node.parent = None
            node.children.clear()
            node.pages.clear()
        self._root = _RadixNode(None, ())
        self._nodes.clear()

    def clear(self) -> None:
        """Drop all tracked prefix radix nodes and release any live page refs."""
        if self.cache.is_suspended:
            raise RuntimeError(
                "VMMPagedCache is suspended; call resume() before clear"
            )
        live_layers = set(self.cache.populated_layers())
        for node in self._nodes:
            for layer, page in node.pages.items():
                if layer in live_layers:
                    self.cache.release_page(page, layer)
            node.parent = None
            node.children.clear()
            node.pages.clear()
        self._root = _RadixNode(None, ())
        self._nodes.clear()

    # -- helpers -----------------------------------------------------------

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _tokens(self, tokens: Sequence[int] | Tensor) -> list[int]:
        if isinstance(tokens, Tensor):
            tokens = tokens.cpu().tolist()
        return [int(token) for token in tokens]

    def _path(
        self,
        token_list: list[int],
        max_blocks: int,
        layers: tuple[int, ...],
    ) -> list[_RadixNode]:
        node = self._root
        path: list[_RadixNode] = []
        for block_idx in range(max_blocks):
            if block_idx * self.block_size >= len(token_list):
                break
            key = tuple(
                token_list[
                    block_idx * self.block_size : (block_idx + 1) * self.block_size
                ]
            )
            child = node.children.get(key)
            if child is None:
                break
            if any(layer not in child.pages for layer in layers):
                break
            path.append(child)
            node = child
        return path

    def cached_prefix_length(
        self, tokens: Sequence[int] | Tensor, *, layer_idx: int | None = None
    ) -> int:
        """Return how many leading tokens currently have shared blocks."""
        token_list = self._tokens(tokens)
        if len(token_list) < self.block_size:
            return 0
        layers = (
            self.cache.populated_layers()
            if layer_idx is None
            else (int(layer_idx),)
        )
        if layer_idx is None and not layers:
            layers = (0,)
        max_blocks = len(token_list) // self.block_size
        path = self._path(token_list, max_blocks, layers)
        return len(path) * self.block_size

    # -- row operations ----------------------------------------------------

    def adopt_prefix(
        self,
        row: int,
        tokens: Sequence[int] | Tensor,
        *,
        layer_idx: int | None = None,
        leave_tokens: int = 1,
        count_stats: bool = True,
    ) -> int:
        """Attach the longest cached full-block prefix to ``row``.

        ``leave_tokens`` reserves uncached tokens at the tail so a prefill
        pass always has at least one query token to produce logits (and, when
        the prompt ends exactly on a block boundary, recomputes the last block
        rather than reusing it without a hidden state).  With ``layer_idx``
        set only that layer's row state is replaced; otherwise all populated
        layers are replaced together.  Returns the number of attached tokens.
        """
        if isinstance(row, bool) or row < 0 or row >= self.cache.batch_size:
            raise IndexError(f"batch index {row} out of range")
        if int(leave_tokens) < 0:
            raise ValueError(f"leave_tokens must be non-negative, got {leave_tokens}")
        if self.cache.is_suspended:
            raise RuntimeError(
                "VMMPagedCache is suspended; call resume() before adopt_prefix"
            )
        token_list = self._tokens(tokens)
        if layer_idx is None:
            layers = self.cache.populated_layers()
        else:
            layers = (int(layer_idx),)
        if layer_idx is None and not layers:
            return 0
        max_tokens = max(0, len(token_list) - max(0, int(leave_tokens)))
        max_blocks = min(len(token_list) // self.block_size, max_tokens // self.block_size)
        path = self._path(token_list, max_blocks, layers)
        matched_tokens = len(path) * self.block_size
        if count_stats:
            self.requests += 1
            if matched_tokens > 0:
                self.prefix_hits += 1
                self.prefix_tokens_matched += matched_tokens
        if matched_tokens > 0:
            stamp = self._tick()
            for node in path:
                node.last_used = stamp
        for layer in layers:
            pages = [node.pages[layer] for node in path]
            self.cache.adopt_row_pages(
                row, pages, matched_tokens, layer_idx=layer
            )
        return matched_tokens

    def register_row_blocks(
        self,
        row: int,
        tokens: Sequence[int] | Tensor,
        *,
        layers: Iterable[int] | None = None,
    ) -> int:
        """Publish every complete token block of ``row`` into the radix tree.

        Blocks already present in the tree are left untouched; new blocks add
        one node reference per populated layer page.  Returns the number of
        newly registered blocks.
        """
        if isinstance(row, bool) or row < 0 or row >= self.cache.batch_size:
            raise IndexError(f"batch index {row} out of range")
        if self.cache.is_suspended:
            raise RuntimeError(
                "VMMPagedCache is suspended; call resume() before register_row_blocks"
            )
        token_list = self._tokens(tokens)
        full_blocks = len(token_list) // self.block_size
        if full_blocks <= 0:
            return 0
        if layers is None:
            layer_list = self.cache.populated_layers()
        else:
            layer_list = tuple(sorted(set(int(layer) for layer in layers)))
        if not layer_list:
            return 0
        # Validate every requested layer has at least `full_blocks` complete
        # blocks cached before retaining any page so partial tail blocks are
        # never published and errors never leak partial page refcounts.
        required_tokens = full_blocks * self.block_size
        populated = set(self.cache.populated_layers())
        for layer in layer_list:
            if layer not in populated:
                raise RuntimeError(f"layer {layer} has not been populated")
            seq_lens = self.cache.row_seq_lengths(layer)
            if seq_lens[row] < required_tokens:
                raise ValueError(
                    f"row {row} in layer {layer} has only {seq_lens[row]} cached "
                    f"tokens; cannot register {full_blocks} full blocks "
                    f"({required_tokens} tokens)"
                )
        node = self._root
        stamp = self._tick()
        added = 0
        for block_idx in range(full_blocks):
            key = tuple(
                token_list[
                    block_idx * self.block_size : (block_idx + 1) * self.block_size
                ]
            )
            child = node.children.get(key)
            if child is None:
                pages: dict[int, int] = {}
                for layer in layer_list:
                    page = self.cache.row_block_page(row, block_idx, layer)
                    self.cache.retain_page(page, layer)
                    pages[layer] = page
                child = _RadixNode(node, key, pages)
                node.children[key] = child
                self._nodes.add(child)
                self.blocks_registered += 1
                added += 1
            else:
                for layer in layer_list:
                    if layer not in child.pages:
                        page = self.cache.row_block_page(row, block_idx, layer)
                        self.cache.retain_page(page, layer)
                        child.pages[layer] = page
            child.last_used = stamp
            node = child
        return added

    def release_row(self, row: int) -> None:
        """Drop one row's references while keeping published blocks cached."""
        self.cache.drop_rows([row])

    # -- eviction ----------------------------------------------------------

    def _evictable(self, node: _RadixNode) -> bool:
        if node.children or not node.pages:
            return False
        populated = set(self.cache.populated_layers())
        for layer, page in node.pages.items():
            if layer not in populated:
                return False
            if self.cache.page_refcount(page, layer) != 1:
                return False
        return True

    def evict(self, needed_pages: int) -> int:
        """Evict least-recently-used leaf nodes until enough pages are free.

        Each node releases one page in every populated layer.  Returns the
        number of nodes evicted.
        """
        needed = int(needed_pages)
        if needed <= 0:
            return 0
        evicted = 0
        while evicted < needed:
            candidate = None
            for node in self._nodes:
                if not self._evictable(node):
                    continue
                if candidate is None or node.last_used < candidate.last_used:
                    candidate = node
            if candidate is None:
                break
            parent = candidate.parent
            if parent is not None:
                parent.children.pop(candidate.key, None)
            for layer, page in candidate.pages.items():
                self.cache.release_page(page, layer)
            candidate.pages.clear()
            self._nodes.discard(candidate)
            self.blocks_evicted += 1
            evicted += 1
        return evicted

    # -- introspection -----------------------------------------------------

    @property
    def num_cached_blocks(self) -> int:
        return len(self._nodes)

    def stats(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "prefix_hits": self.prefix_hits,
            "prefix_tokens_matched": self.prefix_tokens_matched,
            "blocks_registered": self.blocks_registered,
            "blocks_evicted": self.blocks_evicted,
            "cached_blocks": len(self._nodes),
        }
