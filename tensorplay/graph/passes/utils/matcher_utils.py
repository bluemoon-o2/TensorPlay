"""Use-def graph matcher with literal and overlap controls."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from ...graph import Graph
from ...node import Node
from ...subgraph_rewriter import (
    _attributes_match,
    _candidates_for_anchor,
    _is_contained,
    _match_value,
)

try:
    from tensorplay._C import _graph as _cgraph
except Exception:
    _cgraph = None

__all__ = ["InternalMatch", "SubgraphMatcher"]


@dataclass
class InternalMatch:
    anchors: list[Node]
    nodes_map: dict[Node, Node] = field(default_factory=dict)
    placeholder_nodes: list[Node] = field(default_factory=list)
    returning_nodes: list[Node] = field(default_factory=list)
    name_node_map: dict[str, Node] = field(default_factory=dict)

    def __copy__(self) -> "InternalMatch":
        return InternalMatch(
            list(self.anchors),
            self.nodes_map.copy(),
            list(self.placeholder_nodes),
            list(self.returning_nodes),
            self.name_node_map.copy(),
        )


def _nodes_from(value: Any):
    if isinstance(value, Node):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _nodes_from(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _nodes_from(item)


class SubgraphMatcher:
    """Find connected pattern subgraphs by recursively matching dependencies.

    A pattern may return several values.  Each value is a sink of the pattern,
    and a match has to produce one target node per sink whose dependencies are
    consistent with the rest of the mapping.  Placeholders act as wildcards
    unless ``match_placeholder`` is set, and literal arguments are compared by
    value unless ``ignore_literals`` is set.
    """

    def __init__(
        self,
        pattern: Graph,
        match_output: bool = False,
        match_placeholder: bool = False,
        remove_overlapping_matches: bool = True,
        ignore_literals: bool = False,
    ) -> None:
        if not pattern.nodes:
            raise ValueError("cannot match an empty pattern")
        for node in pattern.nodes:
            # A dropped result is harmless only when computing it had no effect;
            # such a node can never be part of a match because nothing reads it.
            if (
                node.op != "output"
                and not node.is_impure()
                and len(node.users) == 0
            ):
                raise AssertionError("cannot match a pattern with dead code")
        self.pattern = pattern
        self.match_output = match_output
        self.match_placeholder = match_placeholder
        self.remove_overlapping_matches = remove_overlapping_matches
        self.ignore_literals = ignore_literals

        self.pattern_placeholder_nodes = [
            node for node in pattern.nodes if node.op == "placeholder"
        ]
        output_node = pattern.output_node
        self.pattern_returning_nodes = list(output_node.all_input_nodes)
        if match_output:
            self.pattern_anchors = [output_node]
        else:
            self.pattern_anchors = [
                node
                for node in self.pattern_returning_nodes
                if len(node.users) == 1
            ]

    def _placeholders_match(self, mapping: dict[Node, Node]) -> bool:
        if not self.match_placeholder:
            return True
        return all(
            mapping[node].op == "placeholder"
            for node in self.pattern_placeholder_nodes
            if node in mapping
        )

    def _overlaps(self, matches: list[InternalMatch]) -> list[InternalMatch]:
        kept: list[InternalMatch] = []
        occupied: set[Node] = set()
        for match in matches:
            matched = {
                target
                for source, target in match.nodes_map.items()
                if source.op not in {"placeholder", "output"}
            }
            if occupied & matched:
                continue
            kept.append(match)
            occupied |= matched
        return kept

    def _make_match(self, mapping: dict[Node, Node]) -> InternalMatch:
        return InternalMatch(
            anchors=list(self.pattern_anchors),
            nodes_map=mapping,
            placeholder_nodes=[
                mapping[node]
                for node in self.pattern_placeholder_nodes
                if node in mapping
            ],
            returning_nodes=[
                mapping[node]
                for node in self.pattern_returning_nodes
                if node in mapping
            ],
        )

    def match(self, graph: Graph, node_name_match: str = "") -> list[InternalMatch]:
        if _cgraph is not None and isinstance(graph._nodes, _cgraph._CNodeList):
            if self.match_output:
                cands_per_anchor = [[graph.output_node]]
                anchors = [self.pattern.output_node]
            else:
                anchors = self.pattern_anchors
                cands_per_anchor = [
                    _candidates_for_anchor(graph, anchor) for anchor in anchors
                ]
            if any(not c for c in cands_per_anchor):
                return []
            raw_maps = _cgraph.match_subgraph(
                anchors,
                self.pattern_returning_nodes,
                self.pattern_placeholder_nodes,
                cands_per_anchor,
                self.match_placeholder,
                self.ignore_literals,
                node_name_match,
                _attributes_match,
            )
            matches = [self._make_match(m) for m in raw_maps]
            return self._overlaps(matches) if self.remove_overlapping_matches else matches

        if self.match_output:
            candidates = [(self.pattern.output_node, [graph.output_node])]
        else:
            nodes = [
                node
                for node in graph.nodes
                if node.op not in {"placeholder", "output"}
            ]
            candidates = [(anchor, nodes) for anchor in self.pattern_anchors]

        matches: list[InternalMatch] = []

        def backtrack(
            index: int, mapping: dict[Node, Node], reverse: dict[Node, Node]
        ) -> None:
            if index == len(candidates):
                matches.append(self._make_match(mapping))
                return
            anchor, nodes = candidates[index]
            for node in nodes:
                local_mapping = dict(mapping)
                local_reverse = dict(reverse)
                if not _match_value(
                    anchor,
                    node,
                    local_mapping,
                    local_reverse,
                    ignore_literals=self.ignore_literals,
                    node_name_match=node_name_match,
                ):
                    continue
                if not self._placeholders_match(local_mapping):
                    continue
                backtrack(index + 1, local_mapping, local_reverse)

        if candidates:
            backtrack(0, {}, {})

        returning = set(self.pattern_returning_nodes)
        matches = [
            match
            for match in matches
            if _is_contained(match.nodes_map, returning)
        ]
        if self.remove_overlapping_matches:
            matches = self._overlaps(matches)
        return matches
