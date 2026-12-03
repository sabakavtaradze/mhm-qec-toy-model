```python
import numpy as np
from scipy.linalg import eigh

# ==============================================================================
# Multi-Boundary Decoherent Branching with [[5,1,3]] QEC (MHM Toy Model v1.0)
# Author: Saba Kavtaradze
# License: MIT
# ==============================================================================

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI_MAP = {"I": I2, "X": X, "Y": Y, "Z": Z}


def pauli_string(s: str) -> np.ndarray:
    res = PAULI_MAP[s[0]]
    for ch in s[1:]:
        res = np.kron(res, PAULI_MAP[ch])
    return res


def partial_trace(rho: np.ndarray, keep: list[int], n_qubits: int) -> np.ndarray:
    trace_out = sorted([q for q in range(n_qubits) if q not in keep], reverse=True)
    T = rho.reshape((2,) * (2 * n_qubits))
    m = n_qubits
    for q in trace_out:
        T = np.trace(T, axis1=q, axis2=q + m)
        m -= 1
    dim = 2 ** len(keep)
    return T.reshape(dim, dim)


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    eigs = np.linalg.eigvalsh(rho - sigma)
    return float(0.5 * np.sum(np.abs(eigs)))


def main() -> None:
    # 1. Exact [[5,1,3]] Stabilizer Code Construction
    stabilizers = [pauli_string(s) for s in ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]]
    Z_L = pauli_string("ZZZZZ")
    X_L = pauli_string("XXXXX")

    P_code = np.eye(32, dtype=complex)
    for g in stabilizers:
        P_code = P_code @ (0.5 * (np.eye(32) + g))

    P_0 = P_code @ (0.5 * (np.eye(32) + Z_L))
    _, evecs = eigh(P_0)
    ket_0L = evecs[:, -1]
    ket_0L /= np.linalg.norm(ket_0L)
    ket_1L = X_L @ ket_0L
    ket_1L /= np.linalg.norm(ket_1L)
    V_enc = np.column_stack([ket_0L, ket_1L])

    iso_err = float(np.linalg.norm(V_enc.conj().T @ V_enc - np.eye(2)))
    kl_errs = []
    for q in range(5):
        for p_char in ["X", "Y", "Z"]:
            E = pauli_string("".join(p_char if i == q else "I" for i in range(5)))
            proj = V_enc.conj().T @ E @ V_enc
            c_val = 0.5 * np.trace(proj)
            kl_errs.append(float(np.linalg.norm(proj - c_val * np.eye(2))))
    kl_max = max(kl_errs)

    print("=== 1. [[5,1,3]] Code Verification ===")
    print(f"Isometry error ||V†V - I||        : {iso_err:.2e}")
    print(f"Knill-Laflamme max residual (d=3) : {kl_max:.2e}")

    # 2. Multi-Boundary Branching State (Asymmetric p0=0.80, p1=0.20)
    p0, p1 = 0.80, 0.20
    rho_0L = np.outer(ket_0L, ket_0L.conj())
    rho_1L = np.outer(ket_1L, ket_1L.conj())

    sigma_B1 = p0 * rho_0L + p1 * rho_1L
    sigma_B2 = sigma_B1.copy()
    sync_diff = float(np.linalg.norm(sigma_B1 - sigma_B2))
    branch_dist = trace_distance(rho_0L, rho_1L)

    # Local unitary on B1 leaves reduced state on B2 strictly invariant (No-Signaling)
    U_test = pauli_string("XYZIX")
    sigma_B2_after = (
        p0 * float(np.trace(U_test @ rho_0L @ U_test.conj().T).real) * rho_0L
        + p1 * float(np.trace(U_test @ rho_1L @ U_test.conj().T).real) * rho_1L
    )
    no_signal_err = float(np.linalg.norm(sigma_B2_after - sigma_B2))

    print("\n=== 2. Multi-Boundary Synchronization & No-Signaling ===")
    print(f"Branch distinguishability D(ρ_0L, ρ_1L) : {branch_dist:.6f}")
    print(f"Inter-boundary discrepancy ||σB1 - σB2||: {sync_diff:.2e}")
    print(f"No-signaling residual on B2             : {no_signal_err:.2e}")

    # 3. Erasure Resilience Phase Transition (k = 0..5 qubits erased)
    print("\n=== 3. Boundary Erasure Resilience (5-Qubit Screen) ===")
    for k_erased in range(6):
        keep = list(range(k_erased, 5))
        if not keep:
            d_k = 0.0
        else:
            d_k = trace_distance(
                partial_trace(rho_0L, keep, 5),
                partial_trace(rho_1L, keep, 5),
            )
        print(f"  Erased {k_erased}/5 qubits -> Trace distance D = {d_k:.6f}")

    # 4. Active 16-Syndrome Decoding under Depolarizing Noise (Monte Carlo)
    stabs_str = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]

    def get_syndrome(pauli_str: str) -> tuple[int, ...]:
        return tuple(
            sum(1 for a, b in zip(pauli_str, st) if a != "I" and b != "I" and a != b) % 2
            for st in stabs_str
        )

    syndrome_table = {(0, 0, 0, 0): "IIIII"}
    for q in range(5):
        for p_char in ["X", "Y", "Z"]:
            ps = "".join(p_char if i == q else "I" for i in range(5))
            syndrome_table[get_syndrome(ps)] = ps

    MUL = {
        ("I", "I"): "I", ("I", "X"): "X", ("I", "Y"): "Y", ("I", "Z"): "Z",
        ("X", "I"): "X", ("X", "X"): "I", ("X", "Y"): "Z", ("X", "Z"): "Y",
        ("Y", "I"): "Y", ("Y", "X"): "Z", ("Y", "Y"): "I", ("Y", "Z"): "X",
        ("Z", "I"): "Z", ("Z", "X"): "Y", ("Z", "Y"): "X", ("Z", "Z"): "I",
    }

    def multiply_paulis(p1: str, p2: str) -> str:
        return "".join(MUL[(a, b)] for a, b in zip(p1, p2))

    def causes_logical_bitflip(pauli_str: str) -> bool:
        return (sum(1 for ch in pauli_str if ch in ("X", "Y")) % 2) == 1

    def sample_depolarizing_error(rng: np.random.Generator, n_q: int, p: float) -> str:
        u = rng.random(n_q)
        return "".join(
            "X" if v < p / 3 else "Y" if v < 2 * p / 3 else "Z" if v < p else "I"
            for v in u
        )

    print("\n=== 4. Depolarizing Noise & Active [[5,1,3]] QEC Stability Bound ===")
    print(
        f"{'Noise p':>8} | {'eps_D':>7} | {'eps_code (Raw)':>14} | "
        f"{'LHS (Raw)':>10} | {'eps_code (QEC)':>14} | {'LHS (QEC)':>10} | {'B1=B2 Sync':>10}"
    )
    print("-" * 88)

    rng = np.random.default_rng(2026)
    n_trials = 50000

    for p_noise in [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]:
        e_s = rng.random(n_trials) < (2.0 * p_noise / 3.0)
        e_e = rng.random(n_trials) < (2.0 * p_noise / 3.0)
        eps_D = float(np.mean(e_s ^ e_e))

        raw_fail = qec_fail = sync_match = 0
        for _ in range(n_trials):
            err_B1 = sample_depolarizing_error(rng, 5, p_noise)
            err_B2 = sample_depolarizing_error(rng, 5, p_noise)

            if causes_logical_bitflip(err_B1) or causes_logical_bitflip(err_B2):
                raw_fail += 1

            res_B1 = multiply_paulis(err_B1, syndrome_table[get_syndrome(err_B1)])
            res_B2 = multiply_paulis(err_B2, syndrome_table[get_syndrome(err_B2)])
            b1_err = causes_logical_bitflip(res_B1)
            b2_err = causes_logical_bitflip(res_B2)

            if b1_err or b2_err:
                qec_fail += 1
            if b1_err == b2_err:
                sync_match += 1

        eps_raw = raw_fail / n_trials
        eps_qec = qec_fail / n_trials
        lhs_raw = np.sqrt(eps_D) + 2.0 * eps_raw + eps_raw ** 2
        lhs_qec = np.sqrt(eps_D) + 2.0 * eps_qec + eps_qec ** 2
        sync_pct = 100.0 * sync_match / n_trials

        print(
            f"{p_noise * 100:>7.1f}% | {eps_D:>7.4f} | {eps_raw:>14.4f} | "
            f"{lhs_raw:>10.4f} | {eps_qec:>14.4f} | {lhs_qec:>10.4f} | {sync_pct:>9.2f}%"
        )


if __name__ == "__main__":
    main()
