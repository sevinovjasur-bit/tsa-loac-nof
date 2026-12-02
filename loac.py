"""Recursive identification and control-action formation for LOAC (Sections 3.3 and 4)."""
import numpy as np

import config as C


# ------------------------------------------------------------------ recursive identification
class RLS:
    """Joint RLS for the rows of B with exponential forgetting, trace limit and innovation variances."""

    def __init__(self, n_y=4, n_u=4, lam=None, P0=None, trP_max=None, lam_s=None):
        self.lam = C.CTRL["lam"] if lam is None else lam
        self.trP_max = C.CTRL["trP_max"] if trP_max is None else trP_max
        self.lam_s = C.CTRL["lam_s"] if lam_s is None else lam_s
        self.B = np.zeros((n_y, n_u))
        self.P = np.eye(n_u) * (C.CTRL["P0"] if P0 is None else P0)
        self.s2 = np.full(n_y, 1e-2)

    def update(self, phi, dy):
        P = self.P
        eps = dy - self.B @ phi
        Pphi = P @ phi
        den = self.lam + phi @ Pphi
        K = Pphi / den
        self.B = self.B + np.outer(eps, K)
        P = (P - np.outer(K, Pphi)) / self.lam
        P = 0.5 * (P + P.T)
        tr = np.trace(P)
        if tr > self.trP_max:
            P *= self.trP_max / tr
        self.P = P
        # a-priori innovation variance (normalised by the prediction variance factor)
        self.s2 = self.lam_s * self.s2 + (1 - self.lam_s) * eps ** 2 / den
        return eps


# ------------------------------------------------------------------ factorisations
def pivoted_ldl(M, tau):
    """Square-root-free LDL^T with complete diagonal pivoting, stopped when max remaining pivot <= tau.

    Returns r, perm (list), Lr (n x r, rows in pivot order), d (r), S (residual Schur complement), flops.
    """
    A = np.array(M, float)
    n = A.shape[0]
    perm = list(range(n))
    L = np.zeros((n, n))
    d = []
    flops = 0
    r = 0
    for j in range(n):
        diag = np.diag(A)[j:]
        p = j + int(np.argmax(diag))
        if A[p, p] <= tau:
            break
        if p != j:
            A[[j, p], :] = A[[p, j], :]
            A[:, [j, p]] = A[:, [p, j]]
            L[[j, p], :j] = L[[p, j], :j]
            perm[j], perm[p] = perm[p], perm[j]
        dj = A[j, j]
        col = A[j + 1:, j] / dj
        flops += n - j - 1
        L[j, j] = 1.0
        L[j + 1:, j] = col
        m = n - j - 1
        A[j + 1:, j + 1:] -= dj * np.outer(col, col)       # symmetric rank-one Schur update
        flops += m * (m + 1)                                 # m(m+1)/2 entries, 2 flops each
        A[j + 1:, j] = 0.0
        A[j, j + 1:] = 0.0
        d.append(dj)
        r += 1
    S = A[r:, r:].copy()
    return r, perm, L[:, :r], np.array(d), S, flops


def nof_pinv(M, tau, regularize=True):
    """Skeleton (non-orthogonal full-rank) pseudo-inverse from pivoted LDL^T (Section 4.2).

    Returns Mplus (n x n), projector onto range(G), rank r, pivots d, flop count.
    """
    n = M.shape[0]
    r, perm, Lr, d, S, flops = pivoted_ldl(M, tau)
    if r == 0:
        return np.zeros((n, n)), np.zeros((n, n)), 0, d, flops
    Pi = np.zeros((n, n))
    Pi[np.arange(n), perm] = 1.0                    # (Pi M Pi^T) = rows in pivot order
    G = Pi.T @ Lr                                    # n x r
    H = G.T @ G                                      # r x r SPD
    flops += r * (r + 1) * n                         # symmetric product
    Hc = np.linalg.cholesky(H)
    Hinv = np.linalg.solve(Hc.T, np.linalg.solve(Hc, np.eye(r)))
    flops += r ** 3 // 3 + 2 * r ** 3 // 1           # Cholesky + explicit inverse of r x r
    alpha = tau ** 2 if regularize else 0.0
    dinv = d / (d ** 2 + alpha)
    K = G @ Hinv                                     # n x r
    flops += 2 * n * r * r
    Mplus = (K * dinv) @ K.T
    flops += n * r + n * n * (2 * r)
    Pg = K @ G.T
    flops += n * n * 2 * r
    return Mplus, Pg, r, d, flops


def nof_apply(M, tau, g, grad=None, eta=0.0):
    """Control increment of Section 3.8 in matrix-vector form, as it would be coded on a PLC.

    du = G H^{-1} D~ H^{-1} G^T g  -  eta (I - G H^{-1} G^T) grad/||grad||   (grad optional)
    Every floating-point operation is counted (additions, multiplications, divisions, square roots).
    Returns du, rank r, pivots d, flop count.
    """
    n = M.shape[0]
    r, perm, Lr, d, S, flops = pivoted_ldl(M, tau)
    if r == 0:
        return np.zeros(n), 0, d, flops
    G = np.zeros((n, r))
    G[perm, :] = Lr                      # G = T^T L (row permutation, no arithmetic)
    # H = G^T G (symmetric: r(r+1)/2 entries, n mult + (n-1) add each)
    H = G.T @ G
    flops += (r * (r + 1) // 2) * (2 * n - 1)
    # Cholesky H = C C^T, explicit loops
    Cm = np.zeros((r, r))
    for j in range(r):
        s = H[j, j] - np.dot(Cm[j, :j], Cm[j, :j])
        flops += 2 * j + 1                        # j mult, j-1 add, 1 sub (j > 0), 1 sqrt
        Cm[j, j] = np.sqrt(s)
        for i in range(j + 1, r):
            Cm[i, j] = (H[i, j] - np.dot(Cm[i, :j], Cm[j, :j])) / Cm[j, j]
            flops += 2 * j + 1
    def solve(b):
        nonlocal flops
        z = np.zeros(r)
        for i in range(r):
            z[i] = (b[i] - np.dot(Cm[i, :i], z[:i])) / Cm[i, i]
            flops += 2 * i + 1
        x = np.zeros(r)
        for i in reversed(range(r)):
            x[i] = (z[i] - np.dot(Cm[i + 1:, i], x[i + 1:])) / Cm[i, i]
            flops += 2 * (r - 1 - i) + 1
        return x
    a = G.T @ g
    flops += r * (2 * n - 1)
    w = solve(a)
    filt = d / (d * d + tau * tau)
    flops += 4 * r
    w = solve(filt * w)
    flops += r
    du = G @ w
    flops += n * (2 * r - 1)
    if grad is not None and eta > 0:
        gn = grad / np.linalg.norm(grad)
        flops += 3 * n + 1
        b = G.T @ gn
        flops += r * (2 * n - 1)
        c = solve(b)
        p = gn - G @ c
        flops += n * (2 * r - 1) + n
        du = du - eta * p
        flops += 2 * n
    return du, r, d, flops


def tsvd_pinv(M, tau):
    """Truncated eigen/SVD pseudo-inverse of symmetric PSD M with the same threshold and filter."""
    w, V = np.linalg.eigh(M)
    keep = w > tau
    Vk = V[:, keep]
    wk = w[keep]
    Mplus = (Vk / wk) @ Vk.T
    Pg = Vk @ Vk.T
    return Mplus, Pg, int(keep.sum())


def threshold(M, Bhat, rls, Q, gamma, eps0=None):
    """Perturbation-matched rank threshold tau_k (Section 4.3)."""
    eps0 = C.CTRL["eps0"] if eps0 is None else eps0
    dB = np.sqrt(np.sum(Q * rls.s2) * np.trace(rls.P))
    nB = np.linalg.norm(np.sqrt(Q)[:, None] * Bhat, "fro")
    return max(eps0 * np.trace(M), gamma * (2 * nB * dB + dB ** 2)), dB


# ------------------------------------------------------------------ energy objective
def energy_grad_norm(u_phys):
    """Gradient of E(u) = F_r c_p (T_r - 40) t_h / t_ads with respect to the normalised inputs."""
    t, F, T, th = u_phys
    E = F * (T - 40.0) * th / t
    g = np.array([-E / t, E / F, E / (T - 40.0), E / th]) * (np.array(C.U_MAX) - np.array(C.U_MIN))
    return g / np.linalg.norm(g)


# ------------------------------------------------------------------ control laws
def control_increment(kind, M, g, Bhat, rls, Q, u_phys, gamma=None, rho=None, eta=None, w_energy=None):
    """Unconstrained increment for the LOAC variants. Returns du, info dict."""
    gamma = C.CTRL["gamma"] if gamma is None else gamma
    rho = C.CTRL["rho"] if rho is None else rho
    eta = C.CTRL["eta"] if eta is None else eta
    w_energy = C.CTRL["w_energy"] if w_energy is None else w_energy
    n = M.shape[0]
    info = {}
    if kind == "DI":
        du = np.linalg.solve(M, g)
    elif kind in ("TR", "TR-E"):
        rhs = g.copy()
        if kind == "TR-E":
            rhs = rhs - 0.5 * w_energy * energy_grad_norm(u_phys)
        du = np.linalg.solve(M + rho * np.eye(n), rhs)
    elif kind == "TSVD":
        tau, _ = threshold(M, Bhat, rls, Q, gamma)
        Mp, Pg, r = tsvd_pinv(M, tau)
        du = Mp @ g
        info.update(rank=r, tau=tau)
    elif kind in ("NOF", "NOF-E"):
        tau, _ = threshold(M, Bhat, rls, Q, gamma)
        if kind == "NOF-E":
            du, r, d, fl = nof_apply(M, tau, g, energy_grad_norm(u_phys), eta)
        else:
            du, r, d, fl = nof_apply(M, tau, g)
        info.update(rank=r, tau=tau, flops=fl)
    else:
        raise ValueError(kind)
    return du, info
