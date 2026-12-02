"""First-principles cycle-resolved model of one 4A-sieve TSA dehydration bed (Section 3.1).

One call of `TSABed.cycle()` simulates one half-cycle: counter-current heating with the regeneration
settings, idealized cooling and an isothermal adsorption step. Inside a time step the gas phase is
quasi-steady and every cell is passed in flow order. The cell loading is updated implicitly, so the
water balance closes exactly (to round-off) for any step size, and the gas temperature follows the
exact solution of the cell heat-exchange recurrence.
"""
import numpy as np
from numba import njit

import config as C

R_GAS = 8.314


@njit(cache=True)
def _b(T, b303, Qst):
    return b303 * np.exp(Qst / R_GAS * (1.0 / T - 1.0 / 303.15))


@njit(cache=True)
def _cell(q_old, y_in, bT, qm, P, c1):
    """Implicit LDF update of one cell: q = q_old + c1 (y_in - y_eq(q)); returns (q_new, y_out_eq)."""
    # equilibrium loading with the inlet gas bounds the solution
    pin = y_in * P
    q_in = qm * bT * pin / (1.0 + bT * pin)
    lo = min(q_old, q_in)
    hi = max(q_old, q_in)
    hi = min(hi, qm * (1.0 - 1e-12))
    for _ in range(60):
        qm_ = 0.5 * (lo + hi)
        yeq = qm_ / (bT * (qm - qm_)) / P
        f = qm_ - q_old - c1 * (y_in - yeq)
        if f > 0.0:
            hi = qm_
        else:
            lo = qm_
        if hi - lo < 1e-13 * (1.0 + hi):
            break
    q = 0.5 * (lo + hi)
    yeq = q / (bT * (qm - q)) / P
    return q, yeq


@njit(cache=True)
def _heat(q, F_r, Tr, nstep, dt, mc, Cc, ky, qm, b303, Qst, P_reg, M_gas, cp_gas, beta, dHd, loss, T_f):
    N = q.shape[0]
    n_r = F_r / M_gas
    mcp = F_r * cp_gas
    a = np.exp(-mc * ky / n_r)
    eb = np.exp(-beta)
    c1 = n_r * dt / mc * (1.0 - a)
    Ts = np.full(N, T_f)
    Tout = np.empty(nstep + 1)
    Tout[0] = T_f
    water_out = 0.0
    for k in range(nstep):
        Tg = Tr
        y = 0.0
        for jj in range(N):
            j = N - 1 - jj                    # counter-current: product end first
            bT = _b(Ts[j], b303, Qst)
            qn, yeq = _cell(q[j], y, bT, qm, P_reg, c1)
            ads = mc * (qn - q[j]) / dt        # mol/s adsorbed (negative = desorbed)
            q[j] = qn
            y = a * y + (1.0 - a) * yeq
            Tg_out = Ts[j] + (Tg - Ts[j]) * eb
            Ts[j] += (mcp * (Tg - Tg_out) + dHd * ads - loss * (Ts[j] - T_f)) * dt / Cc
            Tg = Tg_out
        Tout[k + 1] = Tg
        water_out += n_r * y * dt
    return Tout, water_out


@njit(cache=True)
def _adsorb(q, y_in, nstep, dt, mc, G, ky, qm, b303, Qst, P_ads, T):
    N = q.shape[0]
    a = np.exp(-mc * ky / G)
    c1 = G * dt / mc * (1.0 - a)
    bT = _b(T, b303, Qst)
    yout = np.empty(nstep)
    for k in range(nstep):
        y = y_in
        for j in range(N):
            qn, yeq = _cell(q[j], y, bT, qm, P_ads, c1)
            q[j] = qn
            y = a * y + (1.0 - a) * yeq
        yout[k] = y
    return yout


class TSABed:
    def __init__(self, p=None):
        self.p = dict(C.PLANT if p is None else p)
        p = self.p
        self.N = int(p["N"])
        self.mc = p["Ms"] / self.N
        self.Cc = self.mc * p["cps"] + p["C_wall"] / self.N

    def cycle(self, q, u, y_in_ppm, cap=1.0, mt=1.0):
        """u = (t_ads h, F_r kg/s, T_r degC, t_h h). Returns new loading, outputs y, auxiliary data."""
        p = self.p
        t_ads, F_r, T_r, t_h = [float(x) for x in u]
        qm = p["qm"] * cap
        ky = p["ky"] * mt
        q = np.minimum(np.asarray(q, float).copy(), qm * (1 - 1e-9))
        n_h = int(round(t_h * 3600.0 / p["dt_reg"]))
        Tout, w_reg = _heat(q, F_r, T_r + 273.15, n_h, p["dt_reg"], self.mc, self.Cc, ky, qm, p["b303"],
                            p["Qst"], p["P_reg"], p["M_gas"], p["cp_gas"], p["beta"], p["dHd"],
                            p["UA"] / self.N, p["T_feed"])
        y_in = y_in_ppm * 1e-6
        n_a = int(round(t_ads * 3600.0 / p["dt_ads"]))
        yout = _adsorb(q, y_in, n_a, p["dt_ads"], self.mc, p["G_feed"], ky, qm, p["b303"], p["Qst"],
                       p["P_ads"], p["T_feed"])
        dtr = p["dt_reg"] / 3600.0
        th = np.arange(len(Tout)) * dtr
        prod_ppm = yout[-1] * 1e6
        y1 = np.log10(max(prod_ppm, p["y_floor_ppm"]))
        y2 = Tout[-1] - 273.15
        idx = np.nonzero(Tout >= p["T_mark"])[0]
        if len(idx):
            i = idx[0]
            f = (p["T_mark"] - Tout[i - 1]) / (Tout[i] - Tout[i - 1])
            y3 = th[i - 1] + f * dtr
        else:
            y3 = t_h
        y4 = float(np.interp(p["t_mark_y4"], th, Tout)) - 273.15
        G = p["G_feed"]
        water_in = G * y_in * t_ads * 3600.0
        water_prod = G * float(np.sum(yout)) * p["dt_ads"]
        heat_J = F_r * p["cp_gas"] * (T_r + 273.15 - p["T_heater_in"]) * t_h * 3600.0
        aux = dict(prod_ppm=prod_ppm, max_prod_ppm=float(yout.max()) * 1e6,
                   water_removed_mol=water_in - water_prod, heat_J=heat_J, duration_h=t_ads,
                   Tout=Tout, yout=yout, water_regen_mol=w_reg)
        return q, np.array([y1, y2, y3, y4]), aux


def duty_GJh(u):
    """Heater duty per hour of adsorption, E(u) = F_r c_p (T_r - 40 degC) t_h / t_ads, GJ/h."""
    t_ads, F_r, T_r, t_h = u
    p = C.PLANT
    return F_r * p["cp_gas"] * (T_r + 273.15 - p["T_heater_in"]) * t_h / t_ads * 3600.0 / 1e9


def to_norm(u):
    lo, hi = np.array(C.U_MIN), np.array(C.U_MAX)
    return (np.asarray(u, float) - lo) / (hi - lo)


def from_norm(un):
    lo, hi = np.array(C.U_MIN), np.array(C.U_MAX)
    return lo + np.asarray(un, float) * (hi - lo)


def css(bed, u, y_in_ppm=500.0, cap=1.0, mt=1.0, n=300, q0=None, tol=1e-6):
    """Cyclic steady state at constant u (loading change below tol mol/kg)."""
    q = np.zeros(bed.N) if q0 is None else np.asarray(q0, float).copy()
    for _ in range(n):
        qn, y, aux = bed.cycle(q, u, y_in_ppm, cap, mt)
        done = np.max(np.abs(qn - q)) < tol
        q = qn
        if done:
            break
    q1, y, aux = bed.cycle(q, u, y_in_ppm, cap, mt)
    return q, y, aux


def gain_matrix(bed, u, y_in_ppm=500.0, cap=1.0, mt=1.0, h=0.03, q0=None):
    """Scaled one-cycle gain matrix d y_bar / d u_bar by central differences from the cyclic steady state."""
    q, y0, _ = css(bed, u, y_in_ppm, cap, mt, q0=q0)
    un = to_norm(u)
    B = np.zeros((4, 4))
    s = np.array(C.Y_SCALE)
    for j in range(4):
        up, dn = un.copy(), un.copy()
        up[j] += h
        dn[j] -= h
        _, yp, _ = bed.cycle(q, from_norm(up), y_in_ppm, cap, mt)
        _, ym, _ = bed.cycle(q, from_norm(dn), y_in_ppm, cap, mt)
        B[:, j] = (yp - ym) / (2 * h) / s
    return B, y0, q
