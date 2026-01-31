# PROBLEM: Constraint–Selection Functionals for Emergent Search

## Minimal setup (structure-first)

Let \(S\) be a finite state space and \(A\) a finite action space.

**Baseline policy**: \(\pi(\cdot\mid s)\) for each \(s\in S\), with full support.

**Constraint mask**: \(m_{\mathcal C}(a,s)\in(0,1]\).

**Constrained policy** (multiplicative masking):
\[
\pi_{\mathcal C}(a\mid s)=\frac{\pi(a\mid s)\,m_{\mathcal C}(a,s)}{Z_{\mathcal C}(s)},
\quad
Z_{\mathcal C}(s)=\sum_{a'\in A}\pi(a'\mid s)\,m_{\mathcal C}(a',s).
\]

**Novelty (tail-shift) functional**:
\[
\mathcal N(\mathcal C;s)=D_{KL}(\pi_{\mathcal C}(\cdot\mid s)\,\|\,\pi(\cdot\mid s)).
\]

**Utility** (fixed state distribution \(d\)):
\[
U(\pi_{\mathcal C})=\mathbb{E}_{s\sim d}\mathbb{E}_{a\sim \pi_{\mathcal C}(\cdot\mid s)}[r(s,a)].
\]

**Output object \(o\)**: an artifact produced by a policy run (e.g., plan graph, tool-call trace, proof sketch, program).

**Assembly proxy** \(A(o)\in\mathbb{R}_{\ge 0}\): a measurable proxy for construction depth/history.
Suggested proxies:
- number of irreversible steps in a plan graph
- tool-call DAG depth
- minimal edit script length (approx)
- dependency chain length in program synthesis

**Repeatability proxy** \(N(o)\in\mathbb{R}_{\ge 0}\): abundance across trials (seeds/prompt variants/agent generations).

## Goal

Develop **provable** and **implementable** functionals \(S(o,\mathcal C)\) and control laws for \(\mathcal C\) such that:

1) The system can target a *Goldilocks zone* where novelty increases without collapsing reliability.
2) High-depth constructions are distinguishable as *selected* rather than accidental.
3) The framework yields stable behavior in benchmarks and supports counterexample-driven improvement.

See `docs/CONJECTURES.md` for theorem targets.
