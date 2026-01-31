# CONJECTURES: prove / disprove / improve

## C1. Goldilocks optimum exists
For a constraint family \(\mathcal C(\lambda)\), define:
\[
G(\lambda)=U(\pi_{\mathcal C(\lambda)})-\gamma\,\bar{\mathcal N}(\mathcal C(\lambda)).
\]
**Conjecture:** Under mild regularity assumptions on \(m_\lambda\) and bounded rewards, \(G(\lambda)\) has at least one maximizer, and under stronger assumptions it is unique.

Deliverables:
- proof of existence (compactness/continuity)
- conditions for uniqueness/unimodality OR counterexample

## C2. Tail-shift monotonicity
For mask families that monotonically tighten (e.g., increasing \(\lambda\) in \(m_\lambda=\exp(-\lambda c)\)):
**Conjecture:** \(\bar{\mathcal N}(\lambda)\) is nondecreasing in \(\lambda\).

Deliverables:
- sufficient conditions OR counterexample

## C3. Controller stability
For:
\[
\lambda_{t+1}=\lambda_t + k(\mathcal N^* - \bar{\mathcal N}(\lambda_t))
\]
**Conjecture:** There exist \(k\) and conditions on \(\bar{\mathcal N}\) such that \(\lambda_t\to \lambda^*\).

Deliverables:
- Lyapunov/contractive proof OR oscillatory/divergent counterexample

## C4. Assembly efficiency reduces “complexity hacking”
Define efficiency:
\[
\eta(o)=\frac{U_{ver}(o)}{1+A(o)}.
\]
**Conjecture:** Optimizing \(\eta\) reduces pathological verbosity relative to optimizing \(A(o)\) directly, without reducing attainable verified utility beyond an explicit bound.

Deliverables:
- formal definition of “complexity hacking” in benchmarks
- theorem OR counterexample

## C5. Selection score predictiveness
**Conjecture:** In benchmark suites, \(S(o,\mathcal C)\) correlates with repeatability of nontrivial solutions better than \(A(o)\) alone.

Deliverables:
- empirical evidence + statistical tests
- proposals for better \(\Phi,\Psi\)
