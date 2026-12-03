# Multi-Boundary Decoherent Branching with `[[5,1,3]]` Quantum Error Correction (MHM Toy Model v1.0)

A reproducible finite-dimensional quantum-information toy model exploring how decoherent macroscopic branches (Quantum Darwinism) can be stably, synchronously, and no-signalingly encoded across multiple holographic boundary screens using the `[[5,1,3]]` stabilizer quantum error-correcting code.

## Overview

In this computational model, a microscopic system $S$ in an asymmetric superposition ($p_0 = 0.80, p_1 = 0.20$) decoheres via an environmental record $E$ and is isometrically encoded across two independent 5-qubit boundary screens ($B_1, B_2$):

$$|\Psi\rangle = \sum_{\alpha \in \{0,1\}} \sqrt{p_\alpha}\, |\alpha\rangle_S \otimes |E_\alpha\rangle_E \otimes \left(V_{\text{enc}}|\alpha\rangle\right)_{B_1} \otimes \left(V_{\text{enc}}|\alpha\rangle\right)_{B_2}$$

where $V_{\text{enc}} : \mathbb{C}^2 \to \mathbb{C}^{32}$ is the exact isometric encoder of the five-qubit `[[5,1,3]]` stabilizer code.

## Verified Properties

Running `mhm_toy_model.py` deterministically (`seed=2026`, $50{,}000$ Monte Carlo trials per noise level) verifies four concrete properties:

1. **Exact `[[5,1,3]]` Encoding:** Isometry error $\|V^\dagger V - I\| = 0$ and Knill–Laflamme single-qubit error residual $R_{\text{KL}} = 0$ across all 15 single-qubit Pauli errors.
2. **Inter-Boundary Synchronization & No-Signaling:** Exact branch distinguishability $D(\rho_{0_L}, \rho_{1_L}) = 1.0$, zero discrepancy between reduced boundary states ($\|\sigma_{B_1} - \sigma_{B_2}\| = 0$), and exact invariance of $B_2$ under local unitary operations on $B_1$.
3. **Erasure Resilience Phase Transition:** Exact preservation of branch distinguishability under arbitrary erasure of up to $k = 2$ out of $5$ boundary qubits ($D = 1.0000$), with a sharp drop to $D = 0.0000$ at $k \ge 3$.
4. **Active Syndrome Decoding under Depolarizing Noise:** Active 16-syndrome decoding preserves the finite-dimensional branch-stability criterion $\text{LHS} = \sqrt{\epsilon_D} + 2\epsilon_{\text{code}} + \epsilon_{\text{code}}^2 < 1$ well beyond the uncorrected breakdown threshold ($p = 8\%$).

### Reproducible Benchmark Output (`seed=2026`)

| Noise $p$ | $\epsilon_D$ | $\epsilon_{\text{code}}$ (Raw) | LHS (Raw) | $\epsilon_{\text{code}}$ (QEC) | LHS (QEC) | $B_1 = B_2$ Sync |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0% | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 100.00% |
| 1.0% | 0.0135 | 0.0639 | 0.2480 | 0.0012 | 0.1184 | 99.88% |
| 2.0% | 0.0251 | 0.1231 | 0.4197 | 0.0049 | 0.1683 | 99.51% |
| 3.0% | 0.0387 | 0.1749 | 0.5770 | 0.0115 | 0.2198 | 98.85% |
| 5.0% | 0.0618 | 0.2707 | 0.8633 | 0.0309 | 0.3113 | 96.93% |
| 8.0% | 0.1012 | 0.3874 | 1.2428 | 0.0691 | 0.4611 | 93.25% |
| 12.0% | 0.1484 | 0.5003 | 1.6362 | 0.1424 | 0.6904 | 86.25% |

## Usage

Requires Python 3.9+, `numpy`, and `scipy`:

```bash
pip install numpy scipy
python mhm_toy_model.py
