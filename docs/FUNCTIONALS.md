# FUNCTIONALS: Canonical forms and recommended variants

## 1) Constrained policy
\[
\pi_{\mathcal C}(a\mid s)=\frac{\pi(a\mid s)\,m_{\mathcal C}(a,s)}{\sum_{a'}\pi(a'\mid s)\,m_{\mathcal C}(a',s)}
\]
where \(m_{\mathcal C}(a,s)\in(0,1]\).

### Recommended mask families
- **Soft ban**: \(m_\lambda(a,s)=\exp(-\lambda\,c(a,s))\)
- **Top-k discouragement**: \(c(a,s)=\mathbb{I}[a\in \text{TopK}_\pi(s)]\)
- **Default-path pruning**: learned classifier marks default strategies, \(c(a,s)\in[0,1]\)

## 2) Novelty / tail shift
\[
\mathcal N(\mathcal C;s)=D_{KL}(\pi_{\mathcal C}(\cdot\mid s)\,\|\,\pi(\cdot\mid s)).
\]
Aggregate:
\[
\bar{\mathcal N}(\mathcal C)=\mathbb{E}_{s\sim d}[\mathcal N(\mathcal C;s)].
\]

## 3) Selection intensity score family

### Baseline family
\[
S(o,\mathcal C)=\Phi(A(o),N(o))\cdot \Psi(\bar{\mathcal N}(\mathcal C)),
\]
with \(\Phi\) increasing in assembly \(A\) and repeatability \(N\), \(\Psi\) decreasing in novelty cost.

### Recommended instance (v1)
\[
S(o,\mathcal C)=\frac{A(o)}{\bar A(\pi)}\cdot \log(1+N(o))\cdot e^{-\alpha \bar{\mathcal N}(\mathcal C)}.
\]

## 4) Goldilocks novelty controller

### Proportional controller
\[
\lambda_{t+1}=\lambda_t + k(\mathcal N^* - \bar{\mathcal N}(\lambda_t)).
\]
where \(\lambda\) parameterizes the mask family \(m_\lambda\).

### Stability target
Provide conditions under which \(\lambda_t\to \lambda^*\) with \(\bar{\mathcal N}(\lambda^*)=\mathcal N^*\).

## 5) Physics-style channel constraints (optional extension)
Treat observer/agent kernels as Markov kernels. Impose:
\[
I(W_{t+\Delta t};G_t\mid X_t)\le \mathcal B\,\Delta t,
\quad
\text{and}\quad
d(w',w)\le c\,\Delta t.
\]
This section is optional; keep it in `docs/APPENDIX_INTERPRETATIONS.md` if used.
