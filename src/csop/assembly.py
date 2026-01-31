"""
Assembly proxy library A(o).

Assembly proxies measure the construction depth/history of an output artifact.
Higher assembly indicates more complex, multi-step construction.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class AssemblyProxy(ABC):
    """Abstract base class for assembly proxies."""

    @abstractmethod
    def compute(self, output: Any) -> float:
        """Compute assembly score for an output artifact."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Proxy name for logging/config."""
        pass


class PlanLengthProxy(AssemblyProxy):
    """
    Assembly = number of steps in a plan.
    Expects output to be a list of steps or have a 'steps' attribute.
    """

    @property
    def name(self) -> str:
        return "plan_length"

    def compute(self, output: Any) -> float:
        if isinstance(output, (list, tuple)):
            return float(len(output))
        if hasattr(output, "steps"):
            return float(len(output.steps))
        if hasattr(output, "__len__"):
            return float(len(output))
        return 0.0


class DAGDepthProxy(AssemblyProxy):
    """
    Assembly = depth of a directed acyclic graph.
    Expects output to be a dict with 'nodes' and 'edges' keys,
    or a list of (parent, child) tuples representing edges.
    """

    @property
    def name(self) -> str:
        return "dag_depth"

    def compute(self, output: Any) -> float:
        if isinstance(output, dict) and "edges" in output:
            edges = output["edges"]
            nodes = output.get("nodes", set())
        elif isinstance(output, list) and all(
            isinstance(e, (tuple, list)) and len(e) == 2 for e in output
        ):
            edges = output
            nodes = set()
            for parent, child in edges:
                nodes.add(parent)
                nodes.add(child)
        else:
            return 0.0

        if not edges:
            return 1.0 if nodes else 0.0

        return float(self._compute_depth(edges, nodes))

    def _compute_depth(
        self, edges: List[Tuple[Any, Any]], nodes: set
    ) -> int:
        """Compute max depth via topological traversal."""
        children: Dict[Any, List[Any]] = {}
        parents: Dict[Any, List[Any]] = {}
        all_nodes = set(nodes)

        for parent, child in edges:
            all_nodes.add(parent)
            all_nodes.add(child)
            children.setdefault(parent, []).append(child)
            parents.setdefault(child, []).append(parent)

        # Find roots (nodes with no parents)
        roots = [n for n in all_nodes if n not in parents or not parents[n]]
        if not roots:
            # Cycle detected or empty graph
            return 0

        # BFS to compute depths
        depths = {r: 1 for r in roots}
        queue = list(roots)

        while queue:
            node = queue.pop(0)
            for child in children.get(node, []):
                new_depth = depths[node] + 1
                if child not in depths or depths[child] < new_depth:
                    depths[child] = new_depth
                    queue.append(child)

        return max(depths.values()) if depths else 0


class EditDistanceProxy(AssemblyProxy):
    """
    Assembly = approximate edit distance from a reference.
    Uses Levenshtein distance for strings, or element-wise comparison for sequences.
    """

    def __init__(self, reference: Any = None):
        self.reference = reference if reference is not None else ""

    @property
    def name(self) -> str:
        return "edit_distance"

    def compute(self, output: Any) -> float:
        if self.reference is None:
            return 0.0

        if isinstance(output, str) and isinstance(self.reference, str):
            return float(self._levenshtein(output, self.reference))

        # For sequences, use element-wise comparison
        if hasattr(output, "__iter__") and hasattr(self.reference, "__iter__"):
            out_list = list(output)
            ref_list = list(self.reference)
            return float(self._sequence_distance(out_list, ref_list))

        return 0.0

    def _levenshtein(self, s1: str, s2: str) -> int:
        """Compute Levenshtein edit distance."""
        if len(s1) < len(s2):
            return self._levenshtein(s2, s1)

        if len(s2) == 0:
            return len(s1)

        prev_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = prev_row[j + 1] + 1
                deletions = curr_row[j] + 1
                substitutions = prev_row[j] + (c1 != c2)
                curr_row.append(min(insertions, deletions, substitutions))
            prev_row = curr_row

        return prev_row[-1]

    def _sequence_distance(self, s1: list, s2: list) -> int:
        """Edit distance for arbitrary sequences."""
        if len(s1) < len(s2):
            return self._sequence_distance(s2, s1)

        if len(s2) == 0:
            return len(s1)

        prev_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = prev_row[j + 1] + 1
                deletions = curr_row[j] + 1
                substitutions = prev_row[j] + (c1 != c2)
                curr_row.append(min(insertions, deletions, substitutions))
            prev_row = curr_row

        return prev_row[-1]


class DependencyChainProxy(AssemblyProxy):
    """
    Assembly = length of longest dependency chain.
    For program synthesis or build systems.
    Expects output with 'dependencies' mapping node -> [deps].
    """

    @property
    def name(self) -> str:
        return "dependency_chain"

    def compute(self, output: Any) -> float:
        if not isinstance(output, dict):
            if hasattr(output, "dependencies"):
                deps = output.dependencies
            else:
                return 0.0
        else:
            deps = output

        if not deps:
            return 0.0

        return float(self._longest_chain(deps))

    def _longest_chain(self, deps: Dict[Any, List[Any]]) -> int:
        """Compute longest dependency chain via DFS with memoization."""
        cache: Dict[Any, int] = {}

        def dfs(node: Any) -> int:
            if node in cache:
                return cache[node]
            if node not in deps or not deps[node]:
                cache[node] = 1
                return 1
            max_child = max(dfs(child) for child in deps[node])
            cache[node] = 1 + max_child
            return cache[node]

        all_nodes = set(deps.keys())
        for children in deps.values():
            all_nodes.update(children)

        if not all_nodes:
            return 0

        return max(dfs(node) for node in all_nodes)


# Registry of available proxies
PROXY_REGISTRY: Dict[str, type] = {
    "plan_length": PlanLengthProxy,
    "dag_depth": DAGDepthProxy,
    "edit_distance": EditDistanceProxy,
    "dependency_chain": DependencyChainProxy,
}


def get_proxy(name: str, **kwargs) -> AssemblyProxy:
    """Factory function to get a proxy by name."""
    if name not in PROXY_REGISTRY:
        raise ValueError(f"Unknown proxy: {name}. Available: {list(PROXY_REGISTRY.keys())}")
    return PROXY_REGISTRY[name](**kwargs)


def compute_assembly(output: Any, proxy: str = "plan_length", **kwargs) -> float:
    """Convenience function to compute assembly with a named proxy."""
    return get_proxy(proxy, **kwargs).compute(output)
