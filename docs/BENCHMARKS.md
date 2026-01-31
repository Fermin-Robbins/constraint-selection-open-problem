# BENCHMARKS

## Objective
Provide small, deterministic, testable environments where:
- A "default" solution exists and can be pruned by constraints
- Novelty rises with constraint until reliability collapses
- Assembly proxies can be computed consistently

## Suites

### 1) Toy MDPs
- `two_path`: one short safe path, one long high-reward path
- `deceptive_shortcut`: short path triggers penalty under verification
- `constraint_flip`: mask toggles which action is "default"

Metrics:
- utility \(U\)
- novelty \(\bar{\mathcal N}\)
- assembly proxy \(A(o)\): plan length or minimal steps
- repeatability \(N(o)\): success rate across seeds

### 2) Planning puzzles (symbolic)
- Tower of Hanoi (small n)
- Gridworld with blocked heuristics

Assembly proxy:
- search tree depth
- number of state expansions

### 3) Agent trace benchmarks (optional)
- tool-call DAG depth
- proof-step count

## Required outputs
- JSONL per run with: config, seed, \(\lambda\), \(U\), \(\bar{\mathcal N}\), \(A\), success/fail labels
- summary CSV
- plots: U vs N, novelty vs reliability, S vs success-rate

---

## Assembly Proxy Library

The `csop.assembly` module provides pluggable assembly proxies. Each proxy measures the construction depth/history of an output artifact.

### Available Proxies

| Proxy | Description | Input Format |
|-------|-------------|--------------|
| `plan_length` | Number of steps in a plan | List, tuple, or object with `.steps` |
| `dag_depth` | Maximum depth of a DAG | List of `(parent, child)` tuples or `{nodes, edges}` dict |
| `edit_distance` | Levenshtein distance from reference | String or sequence |
| `dependency_chain` | Longest chain in dependency graph | Dict mapping node → [dependencies] |

### Usage

```python
from csop.assembly import compute_assembly, get_proxy

# Simple usage
A = compute_assembly(["step1", "step2", "step3"], proxy="plan_length")  # 3.0

# With custom reference for edit distance
proxy = get_proxy("edit_distance", reference="baseline")
A = proxy.compute("modified")  # edit distance from "baseline"

# DAG depth
edges = [("a", "b"), ("b", "c"), ("c", "d")]
A = compute_assembly(edges, proxy="dag_depth")  # 4.0
```

### Extending with Custom Proxies

```python
from csop.assembly import AssemblyProxy, PROXY_REGISTRY

class CustomProxy(AssemblyProxy):
    @property
    def name(self) -> str:
        return "custom"

    def compute(self, output) -> float:
        # Your logic here
        return 0.0

PROXY_REGISTRY["custom"] = CustomProxy
```
