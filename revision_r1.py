"""Computations added in revision R1 (responses to Reviewers 1 and 2).

The original modules (tsa_sim, closed_loop, loac, run_experiments) are reused unchanged. With all options
off, `run()` below reproduces `closed_loop.run()` exactly (checked in stage `check`).

Usage:
    python revision_r1.py check    # reproduction check against data/runs.json
    python revision_r1.py grids    # k_y calibration and grid searches (re-optimization, N = 50, non-isothermal)
    python revision_r1.py runs     # closed-loop runs that do not need the grids
    python revision_r1.py runs2    # closed-loop runs that need the grids
    python revision_r1.py analyze  # all numbers for the revised manuscript -> data/r1_values.json
"""
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from numba import njit
from scipy import stats

import closed_loop as CL
import config as C
import loac
import tsa_sim as S
from tsa_sim import _b, _cell

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SC = C.SCEN
NPROC = 4

SEEDS = [SC["seed0"] + i for i in range(SC["n_runs"])]
EXTRA_S1 = [SC["seed0"] + 100 + i for i in range(20)]
EXTRA40 = [SC["seed0"] + 200 + i for i in range(40)]
TUNE_SEEDS = [101, 102, 103, 104]
GAMMA_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
SEL = dict(rho=0.03, gamma=0.001, eta=0.2, w_energy=0.1, pi=(0.10, 0.10))
KINDS = CL.CTRL_KINDS
LOAC_KINDS = ["DI", "TR", "TSVD", "NOF", "TR-E", "NOF-E"]
MISMATCH = {"UAx0.5": dict(UA=300.0), "UAx2": dict(UA=1200.0), "kyx0.75": dict(ky=0.75 * C.PLANT["ky"])}
U_CAL = [15.5, 0.65, 280.0, 5.0]        # calibration point of k_y (Section 3.2)
REOPT_K = [0, 50, 100, 150, 200]        # re-optimization every 50 half-cycles (about one month)
LO, HI = np.array(C.U_MIN), np.array(C.U_MAX)
YS = np.array(C.Y_SCALE)

# supervisory logic (Section 3.9 of the revised manuscript)
# constants chosen on the four tuning sequences (101-104) by the selection rule of Section 3.10 among
# need_lim in {True, False}, n_feas in {5, 10}, m_fb in {5, 10}
SUP = dict(trigger_ppm=0.5, m_fb=10, s2_lim=1.0, n_feas=5, e_feas=0.4, q_factor=0.1, need_lim=False)


def kw_for(kind, gamma=None):
    g = SEL["gamma"] if gamma is None else gamma
    return {"FIXED": {}, "REOPT": {}, "PI": dict(pi_gains=SEL["pi"]), "DI": {}, "TR": dict(rho=SEL["rho"]),
            "TSVD": dict(gamma=g), "NOF": dict(gamma=g), "TR-E": dict(rho=SEL["rho"], w_energy=SEL["w_energy"]),
            "NOF-E": dict(gamma=g, eta=SEL["eta"])}[kind]


# ======================================================================= non-isothermal adsorption step
@njit(cache=True)
def _adsorb_ni(q, y_in, nstep, dt, mc, G, ky, qm, b303, Qst, P_ads, T_feed, mcp, beta, Cc, loss):
    """Adsorption step with a cell energy balance: heat of adsorption Q_st, gas-solid exchange with beta
    transfer units per cell (as in the heating step) and wall loss. The stiff exchange term is integrated
    exactly over each time step; the gas outlet temperature follows from the cell energy balance."""
    N = q.shape[0]
    a = np.exp(-mc * ky / G)
    c1 = G * dt / mc * (1.0 - a)
    eb = np.exp(-beta)
    kx = mcp * (1.0 - eb) / Cc
    ek = np.exp(-kx * dt)
    Ts = np.full(N, T_feed)
    yout = np.empty(nstep)
    Tmax = T_feed
    for k in range(nstep):
        y = y_in
        Tg = T_feed
        for j in range(N):
            bT = _b(Ts[j], b303, Qst)
            qn, yeq = _cell(q[j], y, bT, qm, P_ads, c1)
            ads = mc * (qn - q[j]) / dt
            q[j] = qn
            y = a * y + (1.0 - a) * yeq
            src = Qst * ads - loss * (Ts[j] - T_feed)
            Teq = Tg + src / (Cc * kx)
            Tnew = Teq + (Ts[j] - Teq) * ek
            Tg = Tg - (Cc * (Tnew - Ts[j]) / dt - src) / mcp
            Ts[j] = Tnew
            if Tnew > Tmax:
                Tmax = Tnew
        yout[k] = y
    return yout, Tmax


class BedNI(S.TSABed):
    """TSA bed with a non-isothermal adsorption step (heating and cooling as in tsa_sim.TSABed)."""

    def cycle(self, q, u, y_in_ppm, cap=1.0, mt=1.0):
        p = self.p
        t_ads, F_r, T_r, t_h = [float(x) for x in u]
        qm = p["qm"] * cap
        ky = p["ky"] * mt
        q = np.minimum(np.asarray(q, float).copy(), qm * (1 - 1e-9))
        n_h = int(round(t_h * 3600.0 / p["dt_reg"]))
        Tout, w_reg = S._heat(q, F_r, T_r + 273.15, n_h, p["dt_reg"], self.mc, self.Cc, ky, qm, p["b303"],
                              p["Qst"], p["P_reg"], p["M_gas"], p["cp_gas"], p["beta"], p["dHd"],
                              p["UA"] / self.N, p["T_feed"])
        y_in = y_in_ppm * 1e-6
        n_a = int(round(t_ads * 3600.0 / p["dt_ads"]))
        mcp = p["G_feed"] * p["M_gas"] * p["cp_gas"]
        yout, Tmax = _adsorb_ni(q, y_in, n_a, p["dt_ads"], self.mc, p["G_feed"], ky, qm, p["b303"], p["Qst"],
                                p["P_ads"], p["T_feed"], mcp, p["beta"], self.Cc, p["UA"] / self.N)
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
        aux = dict(prod_ppm=prod_ppm, max_prod_ppm=float(yout.max()) * 1e6, water_removed_mol=water_in - water_prod,
                   heat_J=heat_J, duration_h=t_ads, Tout=Tout, yout=yout, water_regen_mol=w_reg,
                   Tmax_ads=float(Tmax))
        return q, np.array([y1, y2, y3, y4]), aux


def make_bed(plant=None):
    p = dict(C.PLANT)
    p.update(plant or {})
    if p.get("nonisothermal", False):
        return BedNI(p)
    return S.TSABed(p)


# ======================================================================= calibration and grid search
def calibrate_ky(plant, target=-1.0):
    """k_y such that the cyclic steady state at U_CAL gives y1 = target (0.1 ppmv), by bisection on log k_y."""
    lo, hi = np.log(0.5), np.log(20.0)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        pl = dict(plant, ky=float(np.exp(mid)))
        _, y, _ = S.css(make_bed(pl), U_CAL, C.PLANT["y_feed_ppm"])
        if y[0] > target:            # too much breakthrough -> faster mass transfer needed
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


F_GRID = np.round(np.arange(0.40, 1.2001, 0.05), 3)
T_GRID = np.arange(220.0, 290.01, 10.0)
TH_GRID = np.arange(3.0, 7.001, 0.5)


def _best_tads(args):
    F, T, th, plant, yin, cap, mt = args
    bed = make_bed(plant)
    lo = max(C.U_MIN[0], th + C.PLANT["t_cool"] + C.PLANT["t_switch"])
    hi = C.U_MAX[0]
    q0 = None

    def y1(t):
        nonlocal q0
        q, y, _ = S.css(bed, [t, F, T, th], yin, cap, mt, q0=q0, n=80, tol=1e-5)
        q0 = q
        return y[0]

    if y1(lo) > -1.0:
        return (F, T, th, np.nan, np.nan)
    if y1(hi) <= -1.0:
        t = hi
    else:
        a, b = lo, hi
        for _ in range(8):
            m = 0.5 * (a + b)
            if y1(m) <= -1.0:
                a = m
            else:
                b = m
        t = a
    return (F, T, th, t, S.duty_GJh([t, F, T, th]))


def grid_search(pool, plant=None, yin=500.0, cap=1.0, mt=1.0):
    """Branch-and-bound grid search of grid_opt.py, generalized to plant, feed moisture and aging state."""
    combos = list(itertools.product(F_GRID, T_GRID, TH_GRID))
    lb = [S.duty_GJh([C.U_MAX[0], F, T, th]) for F, T, th in combos]
    order = np.argsort(lb)
    best = np.inf
    rows = []
    i = 0
    while i < len(order):
        batch = [combos[j] + (plant or {}, yin, cap, mt) for j in order[i:i + NPROC] if lb[j] < best]
        if not batch:
            break
        for row in pool.map(_best_tads, batch):
            rows.append(row)
            if not np.isnan(row[4]):
                best = min(best, row[4])
        i += NPROC
    rows = np.array(rows, float)
    ok = ~np.isnan(rows[:, 4])
    k = int(np.nanargmin(np.where(ok, rows[:, 4], np.inf)))
    F, T, th, t, E = rows[k]
    return dict(u=[float(t), float(F), float(T), float(th)], duty=float(E), n_eval=int(len(rows)),
                n_feasible=int(ok.sum()))


def gain_analysis(bed, u, yin=500.0, cap=1.0, mt=1.0):
    B, y0, _ = S.gain_matrix(bed, u, yin, cap, mt)
    U, sv, Vt = np.linalg.svd(B)
    sgn = 1.0 if Vt[-1][2] >= 0 else -1.0
    Bq = np.sqrt(np.array(C.CTRL["Q"]))[:, None] * B
    return dict(sv=sv.tolist(), kappa=float(sv[0] / sv[-1]), kappa_M=float(np.linalg.cond(Bq.T @ Bq)),
                v_min=(sgn * Vt[-1]).tolist(), y=y0.tolist())


# ======================================================================= closed loop (extended copy of CL.run)
def _sched(sched, k):
    ks = sorted(int(x) for x in sched)
    kk = max(x for x in ks if x <= k)
    return np.asarray(sched[str(kk)] if str(kk) in sched else sched[kk], float)


def fd_gain(bed, q, un, yin, cap, mt, h=0.01):
    B = np.zeros((4, 4))
    for j in range(4):
        up, dn = un.copy(), un.copy()
        up[j] += h
        dn[j] -= h
        _, yp, _ = bed.cycle(q, S.from_norm(up), yin, cap, mt)
        _, ym, _ = bed.cycle(q, S.from_norm(dn), yin, cap, mt)
        B[:, j] = (yp - ym) / (2 * h) / YS
    return B


def run(kind, seed, ystar, gamma=None, rho=None, eta=None, w_energy=None, Q=None, noise_mult=1.0, pi_gains=None,
        plant=None, use_dither=True, supervise=False, ystar_sched=None, u_sched=None, record=False,
        true_gain=False):
    p = dict(C.PLANT)
    p.update(plant or {})
    bed = make_bed(p)
    kp, ki = (C.CTRL["pi_kp"], C.CTRL["pi_ki"]) if pi_gains is None else pi_gains
    noise, prbs, dither = CL.random_streams(seed)
    noise = noise * noise_mult
    if not use_dither:
        dither = dither * 0.0
    Qd = np.array(C.CTRL["Q"] if Q is None else Q, float)
    Qnom = Qd.copy()
    Rm = C.CTRL["R"] * np.eye(4)
    ysn = np.asarray(ystar) / YS
    u_test = S.to_norm(C.U_TEST)
    u_fix = S.to_norm(C.U_FIXED)
    if kind in ("FIXED", "PI"):
        u = u_fix.copy()
    elif kind == "REOPT":
        u = S.to_norm(_sched(u_sched, 0))
    else:
        u = u_test.copy()
    q = CL.initial_state(bed, S.from_norm(u))
    rls = loac.RLS()
    n = SC["n_cycles"]
    hist = dict(u=np.zeros((n, 4)), y=np.zeros((n, 4)), ym=np.zeros((n, 4)), prod=np.zeros(n),
                heat=np.zeros(n), dur=np.zeros(n), water=np.zeros(n), rank=np.full(n, -1),
                tau=np.full(n, np.nan), du=np.zeros((n, 4)), flops=np.zeros(n), ystar=np.zeros((n, 4)),
                lim=np.zeros(n, bool), fb=np.zeros(n, bool))
    rec = dict(k=[], M=[], g=[], tau=[], dB=[], Bh=[], Bt=[]) if record else None
    Bt_k = {}
    y_prev = u_prev = e1_prev = None
    in_fb, fb_left, fb_events, e1_fb_prev = False, 0, 0, None
    ehist = []
    q_lowered_at = None
    for k in range(n):
        if kind not in ("FIXED", "PI", "REOPT") and k < SC["n_ident"]:
            u = np.clip(u_test + C.PRBS_AMP * prbs[k], 0, 1)
        if kind == "REOPT":
            u = S.to_norm(_sched(u_sched, k))
        if ystar_sched is not None:
            ysn = _sched(ystar_sched, k) / YS
        hist["ystar"][k] = ysn * YS
        un_applied = u.copy()
        yin, cap, mt = CL.scenario(k)
        if true_gain and k >= SC["n_ident"]:
            Bt_k[k] = fd_gain(bed, q, un_applied, yin, cap, mt)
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
        if kind not in ("FIXED", "PI", "REOPT") and y_prev is not None:
            rls.update(un_applied - u_prev, ybar - y_prev)
        if kind in ("FIXED", "REOPT"):
            u_next = u_fix.copy() if kind == "FIXED" else u
        elif kind == "PI":
            e1 = ysn[0] - ybar[0]
            if k >= SC["n_ident"] - 1:
                du1 = kp * (e1 - (e1_prev if e1_prev is not None else e1)) + ki * e1
                du1 = np.clip(du1, -C.CTRL["du_max"], C.CTRL["du_max"])
                u_next = u.copy()
                u_next[0] += du1
                u_next = CL.project_constraints(u_next)
            else:
                u_next = u_fix.copy()
            e1_prev = e1
        elif k >= SC["n_ident"] - 1:
            e = ysn - ybar
            Bh = rls.B
            if supervise:
                # setpoint-feasibility check of the temperature features
                ehist.append(e.copy())
                if len(ehist) >= SUP["n_feas"]:
                    last = np.array(ehist[-SUP["n_feas"]:])
                    at_lim = bool(np.any((u[1:] <= 1e-3) | (u[1:] >= 1 - 1e-3))) or not SUP["need_lim"]
                    for i in (1, 2, 3):
                        same = np.all(last[:, i] > SUP["e_feas"]) or np.all(last[:, i] < -SUP["e_feas"])
                        if at_lim and same and Qd[i] >= Qnom[i] * 0.999:
                            Qd[i] = Qnom[i] * SUP["q_factor"]
                            if q_lowered_at is None:
                                q_lowered_at = k
                trig = (ym[0] > np.log10(SUP["trigger_ppm"])) or (float(np.max(rls.s2)) > SUP["s2_lim"])
                if not in_fb and k >= SC["n_ident"] and trig:
                    in_fb, fb_left, e1_fb_prev = True, SUP["m_fb"], None
                    fb_events += 1
            M = Bh.T @ (Qd[:, None] * Bh) + Rm
            g = Bh.T @ (Qd * e)
            if supervise and in_fb:
                # fallback: fixed regeneration settings with condition-based switching of t_ads
                e1 = ysn[0] - ybar[0]
                du1 = kp * (e1 - (e1_fb_prev if e1_fb_prev is not None else e1)) + ki * e1
                e1_fb_prev = e1
                u_next = u.copy()
                u_next[1:] = u_fix[1:]
                u_next[0] += np.clip(du1, -C.CTRL["du_max"], C.CTRL["du_max"])
                u_next = CL.project_constraints(u_next)
                hist["fb"][k] = True
                fb_left -= 1
                if fb_left <= 0:
                    if ym[0] <= np.log10(SUP["trigger_ppm"]):
                        in_fb = False
                    else:
                        fb_left = 1
            else:
                du, info = loac.control_increment(kind, M, g, Bh, rls, Qd, S.from_norm(u), gamma=gamma, rho=rho,
                                                  eta=eta, w_energy=w_energy)
                if "rank" in info:
                    hist["rank"][k] = info["rank"]
                    hist["tau"][k] = info["tau"]
                    if supervise and info["rank"] == 0 and k >= SC["n_ident"]:
                        in_fb, fb_left, e1_fb_prev = True, SUP["m_fb"], None
                        fb_events += 1
                if "flops" in info:
                    hist["flops"][k] = info["flops"]
                du_raw = du
                du = np.clip(du, -C.CTRL["du_max"], C.CTRL["du_max"])
                u_lim = CL.project_constraints(u + du)
                hist["lim"][k] = bool(np.any(du != du_raw) or np.any(np.abs(u_lim - (u + du)) > 1e-12))
                u_next = u_lim
                u_next = np.clip(u_next + C.DITHER * dither[k], 0.0, 1.0)
                u_next = CL.project_constraints(u_next)
            if record:
                tau_k, dB = loac.threshold(M, Bh, rls, Qd, SEL["gamma"] if gamma is None else gamma)
                rec["k"].append(k)
                rec["M"].append(M.tolist())
                rec["g"].append(g.tolist())
                rec["tau"].append(float(tau_k))
                rec["dB"].append(float(dB))
                rec["Bh"].append(Bh.tolist())
                rec["Bt"].append(Bt_k[k].tolist() if k in Bt_k else None)
        else:
            u_next = u
        y_prev = ybar
        u_prev = un_applied
        u = u_next
    hist["fb_events"] = fb_events
    hist["q_lowered_at"] = q_lowered_at
    if record:
        hist["rec"] = rec
    return hist


def metrics(h, ystar):
    """closed_loop.metrics, with deviations measured from the (possibly time-varying) setpoints."""
    m = CL.metrics(h, ystar)
    k0 = SC["n_ident"]
    ys = h["ystar"][k0:]
    y = h["y"][k0:]
    m["e1"] = float(np.mean(np.abs(y[:, 0] - ys[:, 0])))
    m["e2"] = float(np.mean(np.abs(y[:, 1] - ys[:, 1])))
    m["fb_frac"] = float(np.mean(h["fb"][k0:]))
    m["fb_events"] = int(h["fb_events"])
    m["q_lowered_at"] = h["q_lowered_at"]
    m["lim_frac"] = float(np.mean(h["lim"][k0 - 1:-1]))
    m["floor_cycles"] = int(np.sum(h["ym"][k0:, 0] <= np.log10(C.PLANT["y_floor_ppm"]) + 1e-12))
    return m


def _task(args):
    tag, kind, seed, ystar, kw, keep = args
    h = run(kind, seed, ystar, **kw)
    m = metrics(h, ystar)
    out = dict(tag=tag, kind=kind, seed=seed, m=m, gamma=kw.get("gamma"))
    if keep:
        out["u"] = h["u"].tolist()
        out["rank"] = h["rank"].tolist()
        out["rec"] = h.get("rec")
    return out


def run_pool(tasks, label):
    t0 = time.time()
    with Pool(NPROC) as pool:
        out = list(pool.imap_unordered(_task, tasks, chunksize=1))
    print(label, len(tasks), "runs", round(time.time() - t0), "s", flush=True)
    return out


def load(name):
    with open(os.path.join(DATA, name)) as fh:
        return json.load(fh)


def save(obj, name):
    with open(os.path.join(DATA, name), "w") as fh:
        json.dump(obj, fh)


def nominal_ystar():
    return load("results.json")["opt"]["ystar"]


# ======================================================================= stages
def stage_check():
    ys = nominal_ystar()
    stored = load("runs.json")
    for kind in ("NOF-E", "TR", "PI", "FIXED"):
        s = SEEDS[3]
        m = metrics(run(kind, s, ys, **kw_for(kind)), ys)
        r = stored[kind][str(s)]
        print(kind, s, "duty", m["duty"], r["duty"], "offspec", m["offspec"], r["offspec"],
              "e1", m["e1"], r["e1"], "OK" if abs(m["duty"] - r["duty"]) < 1e-12 and m["offspec"] == r["offspec"]
              else "MISMATCH")
    print("calibration of the nominal plant: k_y =", calibrate_ky({}), "(paper: 4.23)")


def stage_grids():
    t0 = time.time()
    out = {}
    with Pool(NPROC) as pool:
        # monthly re-optimization with the current feed moisture and aging state (k = 0 is the fresh optimum)
        out["reopt"] = {}
        for k in REOPT_K:
            yin, cap, mt = CL.scenario(k)
            if k == 0:
                r = dict(u=load("grid_opt.json")["u"], duty=load("grid_opt.json")["duty"])
            else:
                r = grid_search(pool, {}, yin, cap, mt)
            _, ys, _ = S.css(make_bed(), r["u"], yin, cap, mt)
            r.update(yin=yin, cap=cap, mt=mt, ystar=ys.tolist())
            out["reopt"][str(k)] = r
            print("reopt", k, r["u"], round(r["duty"], 4), round(time.time() - t0), "s", flush=True)
            save(out, "r1_grids.json")
        # model variants: N = 50 cells and non-isothermal adsorption, each with k_y recalibrated
        for name, pl in (("N50", dict(N=50)), ("NI", dict(nonisothermal=True))):
            ky = calibrate_ky(pl)
            pl = dict(pl, ky=ky)
            r = grid_search(pool, pl)
            bed = make_bed(pl)
            _, ys, aux = S.css(bed, r["u"], 500.0)
            r.update(plant=pl, ky=ky, ystar=ys.tolist(), gain=gain_analysis(bed, r["u"]))
            if name == "NI":
                r["Tmax_ads_K"] = aux["Tmax_ads"]
            out[name] = r
            print(name, "ky", ky, r["u"], round(r["duty"], 4), round(time.time() - t0), "s", flush=True)
            save(out, "r1_grids.json")


def stage_runs():
    ys = nominal_ystar()
    tasks = []
    # instrumented nominal runs: matrices for Section 4.6, limit activity, floor cycles, true gain
    tasks += [("rec_nom", "NOF", s, ys, dict(kw_for("NOF"), record=True), True) for s in SEEDS]
    tasks += [("tg_nom", "NOF-E", s, ys, dict(kw_for("NOF-E"), record=True, true_gain=True), True) for s in SEEDS]
    tasks += [("tg_noise4", "NOF-E", s, ys, dict(kw_for("NOF-E"), noise_mult=4.0, record=True, true_gain=True),
               True) for s in SEEDS]
    tasks += [("tg_nodither", "NOF-E", s, ys, dict(kw_for("NOF-E"), use_dither=False, record=True,
                                                    true_gain=True), True) for s in SEEDS]
    for name, pl in MISMATCH.items():
        tasks += [(f"tg_mm_{name}", "NOF-E", s, ys, dict(kw_for("NOF-E"), plant=pl, record=True, true_gain=True),
                   True) for s in SEEDS]
    # forty further nominal sequences (fifty in total)
    tasks += [("ext40", k, s, ys, kw_for(k), False) for k in KINDS for s in EXTRA40]
    # full supervisory logic
    tasks += [("sup_noise4", "NOF-E", s, ys, dict(kw_for("NOF-E"), noise_mult=4.0, supervise=True), False)
              for s in SEEDS + EXTRA_S1]
    tasks += [("sup_UAx2", "NOF-E", s, ys, dict(kw_for("NOF-E"), plant=MISMATCH["UAx2"], supervise=True), False)
              for s in SEEDS]
    tasks += [("sup_nom", "NOF-E", s, ys, dict(kw_for("NOF-E"), supervise=True), False) for s in SEEDS]
    out = run_pool(tasks, "runs")
    save(out, "r1_runs.json")


def stage_runs2():
    grids = load("r1_grids.json")
    ys = nominal_ystar()
    usched = {k: v["u"] for k, v in grids["reopt"].items()}
    ysched = {k: v["ystar"] for k, v in grids["reopt"].items()}
    tasks = [("reopt", "REOPT", s, ysched["0"], dict(u_sched=usched, ystar_sched=ysched), False) for s in SEEDS]
    tasks += [("upd", "NOF-E", s, ysched["0"], dict(kw_for("NOF-E"), ystar_sched=ysched), False) for s in SEEDS]
    out = run_pool(tasks, "runs2a")
    # model variants: gamma re-selected on the tuning runs, then the main comparison
    for name in ("N50", "NI"):
        g = grids[name]
        pl, ysv = g["plant"], g["ystar"]
        sweep = run_pool([(f"{name}_gamma", "NOF", s, ysv, dict(gamma=gm, plant=pl), False)
                          for gm in GAMMA_GRID for s in TUNE_SEEDS], name + " gamma sweep")
        out += sweep
        gsel = select_gamma(sweep)
        print(name, "selected gamma", gsel, flush=True)
        out += run_pool([(f"{name}_main", k, s, ysv, dict(kw_for(k, gsel), plant=pl), False)
                         for k in KINDS for s in SEEDS], name + " main")
    save(out, "r1_runs2.json")


def select_gamma(sweep):
    by = {}
    for o in sweep:
        by.setdefault(o["gamma"], []).append(o["m"])
    return min(by, key=lambda g: (round(np.mean([m["offspec"] for m in by[g]]), 6),
                                  np.mean([m["duty"] for m in by[g]])))


if __name__ == "__main__":
    {"check": stage_check, "grids": stage_grids, "runs": stage_runs, "runs2": stage_runs2}[sys.argv[1]]()
