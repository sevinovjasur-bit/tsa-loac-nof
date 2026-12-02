"""Closed-loop simulation of the TSA unit under the compared controllers (Section 6.1)."""
import numpy as np

import config as C
import loac
import tsa_sim as S

SC = C.SCEN
LO, HI = np.array(C.U_MIN), np.array(C.U_MAX)
YS = np.array(C.Y_SCALE)
CTRL_KINDS = ["FIXED", "PI", "DI", "TR", "TSVD", "NOF", "TR-E", "NOF-E"]


def scenario(k):
    yin = SC["feed_steps"][0][1]
    for k0, v in SC["feed_steps"]:
        if k >= k0:
            yin = v
    f = min(k / SC["n_cycles"], 1.0)
    return yin, 1.0 - SC["cap_loss_end"] * f, 1.0 - SC["mt_loss_end"] * f


def random_streams(seed):
    """Noise, PRBS and dither shared by all controllers for a given run (common random numbers)."""
    rng = np.random.default_rng(seed)
    n = SC["n_cycles"]
    noise = rng.standard_normal((n, 4)) * np.array(SC["noise_sd"])
    prbs = rng.choice([-1.0, 1.0], size=(SC["n_ident"], 4))
    dither = rng.choice([-1.0, 1.0], size=(n, 4))
    return noise, prbs, dither


def project_constraints(un):
    """Box [0,1] and schedule constraint t_ads >= t_h + t_cool + t_switch (normalised coordinates)."""
    un = np.clip(un, 0.0, 1.0)
    # constraint: lo0 + un0*r0 - (lo3 + un3*r3) >= m  <=>  a.un >= b
    r = HI - LO
    m = C.PLANT["t_cool"] + C.PLANT["t_switch"]
    a = np.array([r[0], 0.0, 0.0, -r[3]])
    b = m - LO[0] + LO[3]
    viol = b - a @ un
    if viol > 0:
        un = un + viol * a / (a @ a)
        un = np.clip(un, 0.0, 1.0)
        # after clipping, satisfy with t_ads (the constraint is always reachable by raising t_ads)
        need = (b + r[3] * un[3]) / r[0]
        un[0] = min(max(un[0], need), 1.0)
    return un


_CSS_CACHE = {}


def initial_state(bed, u):
    key = tuple(np.round(u, 6)) + tuple(sorted((k, float(v)) for k, v in bed.p.items()))
    if key not in _CSS_CACHE:
        q, _, _ = S.css(bed, u, SC["feed_steps"][0][1])
        _CSS_CACHE[key] = q
    return _CSS_CACHE[key].copy()


def run(kind, seed, ystar, gamma=None, rho=None, eta=None, w_energy=None, Q=None, noise_mult=1.0, pi_gains=None,
        plant=None,
        use_dither=True):
    p = dict(C.PLANT)
    p.update(plant or {})
    bed = S.TSABed(p)
    kp, ki = (C.CTRL["pi_kp"], C.CTRL["pi_ki"]) if pi_gains is None else pi_gains
    noise, prbs, dither = random_streams(seed)
    noise = noise * noise_mult
    if not use_dither:
        dither = dither * 0.0
    Qd = np.array(C.CTRL["Q"] if Q is None else Q, float)
    Rm = C.CTRL["R"] * np.eye(4)
    ysn = np.asarray(ystar) / YS
    u_test = S.to_norm(C.U_TEST)
    u_fix = S.to_norm(C.U_FIXED)
    if kind == "FIXED":
        u = u_fix.copy()
    elif kind == "PI":
        u = u_fix.copy()
    else:
        u = u_test.copy()
    q = initial_state(bed, S.from_norm(u))
    rls = loac.RLS()
    n = SC["n_cycles"]
    hist = dict(u=np.zeros((n, 4)), y=np.zeros((n, 4)), ym=np.zeros((n, 4)), prod=np.zeros(n),
                heat=np.zeros(n), dur=np.zeros(n), water=np.zeros(n), rank=np.full(n, -1),
                tau=np.full(n, np.nan), du=np.zeros((n, 4)), flops=np.zeros(n))
    y_prev = None
    u_prev = None
    e1_prev = None
    for k in range(n):
        # --- input for this half-cycle
        if kind not in ("FIXED", "PI") and k < SC["n_ident"]:
            u = np.clip(u_test + C.PRBS_AMP * prbs[k], 0, 1)
        un_applied = u.copy()
        yin, cap, mt = scenario(k)
        q, ytrue, aux = bed.cycle(q, S.from_norm(un_applied), yin, cap, mt)
        ym = ytrue + noise[k]
        ym[0] = max(ym[0], np.log10(C.PLANT["y_floor_ppm"]))
        hist["u"][k] = un_applied
        hist["y"][k] = ytrue
        hist["ym"][k] = ym
        hist["prod"][k] = aux["prod_ppm"]
        hist["heat"][k] = aux["heat_J"]
        hist["dur"][k] = aux["duration_h"]
        hist["water"][k] = aux["water_removed_mol"]
        if u_prev is not None:
            hist["du"][k] = un_applied - u_prev
        ybar = ym / YS
        # --- identification
        if kind not in ("FIXED", "PI") and y_prev is not None:
            rls.update(un_applied - u_prev, ybar - y_prev)
        # --- next input
        if kind == "FIXED":
            u_next = u_fix.copy()
        elif kind == "PI":
            e1 = ysn[0] - ybar[0]
            if k >= SC["n_ident"] - 1:
                du1 = kp * (e1 - (e1_prev if e1_prev is not None else e1)) + ki * e1
                du1 = np.clip(du1, -C.CTRL["du_max"], C.CTRL["du_max"])
                u_next = u.copy()
                u_next[0] += du1
                u_next = project_constraints(u_next)
            else:
                u_next = u_fix.copy()
            e1_prev = e1
        elif k >= SC["n_ident"] - 1:
            e = ysn - ybar
            Bh = rls.B
            M = Bh.T @ (Qd[:, None] * Bh) + Rm
            g = Bh.T @ (Qd * e)
            du, info = loac.control_increment(kind, M, g, Bh, rls, Qd, S.from_norm(u), gamma=gamma, rho=rho,
                                              eta=eta, w_energy=w_energy)
            if "rank" in info:
                hist["rank"][k] = info["rank"]
                hist["tau"][k] = info["tau"]
            if "flops" in info:
                hist["flops"][k] = info["flops"]
            du = np.clip(du, -C.CTRL["du_max"], C.CTRL["du_max"])
            u_next = project_constraints(u + du)
            u_next = np.clip(u_next + C.DITHER * dither[k], 0.0, 1.0)
            u_next = project_constraints(u_next)
        else:
            u_next = u
        y_prev = ybar
        u_prev = un_applied
        u = u_next
    return hist


def metrics(h, ystar, k0=None):
    k0 = SC["n_ident"] if k0 is None else k0
    sl = slice(k0, None)
    prod = h["prod"][sl]
    y = h["y"][sl]
    du = h["du"][sl]
    heat = h["heat"][sl].sum()
    hours = h["dur"][sl].sum()
    water_t = h["water"][sl].sum() * 0.018015 / 1000.0
    out = dict(
        offspec=int(np.sum(prod > C.PLANT["spec_ppm"])),
        max_ppm=float(prod.max()),
        e1=float(np.mean(np.abs(y[:, 0] - ystar[0]))),
        e2=float(np.mean(np.abs(y[:, 1] - ystar[1]))),
        e3=float(np.mean(np.abs(y[:, 2] - ystar[2]))),
        e4=float(np.mean(np.abs(y[:, 3] - ystar[3]))),
        duty=float(heat / hours / 1e9),
        spec_duty=float(heat / 1e9 / water_t),
        du=float(np.mean(np.linalg.norm(du, axis=1))),
        hours=float(hours),
    )
    r = h["rank"][sl]
    if np.any(r >= 0):
        vals, cnt = np.unique(r[r >= 0], return_counts=True)
        out["rank_counts"] = {int(v): int(c) for v, c in zip(vals, cnt)}
    return out

