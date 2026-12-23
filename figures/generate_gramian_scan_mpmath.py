"""Compute 300-digit CARE norm ||P_care^-||_2 vs Prop. 6.1 Gramian bound 1/lambda_min(W_s)."""
import csv
from pathlib import Path
import numpy as np
import mpmath as mp

mp.mp.dps = 300


def neg_care(a_vals, b_vals, c_vals):
    m = len(a_vals)
    H = mp.matrix(2 * m, 2 * m)
    for p in range(m):
        H[p, p] = mp.mpf(float(a_vals[p]))
        H[p + m, p + m] = -mp.mpf(float(a_vals[p]))
        for q in range(m):
            H[p, q + m] = -mp.mpf(float(b_vals[p])) * mp.mpf(float(b_vals[q]))
            H[p + m, q] = -mp.mpf(float(c_vals[p])) * mp.mpf(float(c_vals[q]))
    E, V = mp.eig(H)
    anti = [t for t in range(2 * m) if mp.re(E[t]) > 0]
    assert len(anti) == m, f"Expected {m} antistable eigenvalues, got {len(anti)}"
    U1 = mp.matrix(m, m)
    U2 = mp.matrix(m, m)
    for col, t in enumerate(anti):
        for i in range(m):
            U1[i, col] = V[i, t]
            U2[i, col] = V[i + m, t]
    P = U2 * mp.inverse(U1)
    P = mp.matrix([[mp.re((P[i, j] + P[j, i]) / 2) for j in range(m)] for i in range(m)])
    # Verify CARE residual in 300-digit arithmetic
    A = mp.diag([mp.mpf(float(v)) for v in a_vals])
    bv = mp.matrix([[mp.mpf(float(v))] for v in b_vals])
    cv = mp.matrix([[mp.mpf(float(v))] for v in c_vals])
    Q = cv * cv.T
    Vmat = bv * bv.T
    R = A.T * P + P * A - P * Vmat * P + Q
    relres = float(mp.mnorm(R, 'F') / mp.mnorm(Q, 'F'))
    assert relres < 1e-100, f"CARE residual too large: {relres}"
    return -P, relres


def main():
    m = 24
    idx = np.arange(1, m + 1)
    d = np.linspace(1.0, 2.0, m)
    b = 0.005 * (1.0 + 0.25 * np.sin(0.013 * idx) + 0.10 * np.cos(0.031 * idx))
    c = 0.02 * (1.0 + 0.20 * np.cos(0.017 * idx) - 0.10 * np.sin(0.037 * idx))

    out_path = Path(__file__).resolve().parent.parent / "results" / "bounds" / "gramian_bound_scan.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["m", "k", "norm_Pminus", "gram_lower_bound", "care_relres"])
        for k in range(0, 7):
            sgn = np.ones(m)
            if k > 0:
                sgn[:k] = -1.0
            a = sgn * d
            X_plus, relres = neg_care(a, b, c)
            eigs_x = mp.eigsy(X_plus, eigvals_only=True)
            norm_pminus = float(max(eigs_x))
            if k > 0:
                W = mp.matrix(k, k)
                for p in range(k):
                    for q in range(k):
                        W[p, q] = (mp.mpf(float(b[p])) * mp.mpf(float(b[q]))) / (
                            mp.mpf(float(d[p])) + mp.mpf(float(d[q]))
                        )
                lw = mp.eigsy(W, eigvals_only=True)
                gram_lb = float(1 / min(lw))
            else:
                gram_lb = float("nan")
            writer.writerow([m, k, f"{norm_pminus:.15e}", f"{gram_lb:.15e}", f"{relres:.3e}"])
            print(f"m={m} k={k}: ||P-||_2={norm_pminus:.4e}, 1/lmin(Ws)={gram_lb:.4e}, relres={relres:.2e}")


if __name__ == "__main__":
    main()
