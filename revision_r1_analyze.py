"""Numbers for the revised manuscript (R1) from data/r1_*.json, data/runs.json, data/results.json and
data/curves.json. Writes data/r1_values.json and prints a report.   Usage: python revision_r1_analyze.py
"""
import json
import os

import numpy as np
from scipy import stats

import config as C
import loac
import tsa_sim as S

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SC = C.SCEN
SEEDS = [SC["seed0"] + i for i in range(SC["n_runs"])]
KINDS = ["FIXED", "PI", "DI", "TR", "TSVD", "NOF", "TR-E", "NOF-E"]
LOAC = ["DI", "TR", "TSVD", "NOF", "TR-E"]


def load(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def wil(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a - b, 0):
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def holm(p):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj.tolist()


def boot_ci(x, n=10000, seed=12345):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def c2(r):
    return r + sum((r - j) * 4 ** (j - 1) for j in range(1, r))


def ms(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def main():
    V = {}
    res = load("results.json")
    runs = load("runs.json")

    # ---------------------------------------------------------------- feed saturation (Bukacek correlation)
    T_C, P_kPa = 30.0, 6000.0
    psat = 0.61121 * np.exp((18.678 - T_C / 234.5) * (T_C / (257.14 + T_C)))     # kPa (Buck)
    T_F = T_C * 9 / 5 + 32
    w_lb = 47484.0 * psat / P_kPa + 10 ** (-3083.87 / (T_F + 459.6) + 6.69449)   # lb/MMscf
    ppmv = w_lb / 18.015 / (1e6 / 379.49) * 1e6
    V["sat_ppmv"] = float(ppmv)
    V["sat_lb_MMscf"] = float(w_lb)
    V["feed_frac_sat"] = 500.0 / ppmv

    # ---------------------------------------------------------------- regeneration blower (closed loop at 2.0 MPa)
    u = res["opt"]["u"]
    t_ads, F, T, th = u
    rho = 2.0e6 * C.PLANT["M_gas"] / (0.96 * 8.314 * 313.15)
    P_bl = F / rho * 100e3 / 0.7                       # W, 100 kPa loop pressure drop, efficiency 0.7
    P_avg = P_bl * (th + C.PLANT["t_cool"]) / t_ads    # runs during heating and cooling
    duty_W = S.duty_GJh(u) * 1e9 / 3600
    V["blower"] = dict(rho=rho, P_kW=P_bl / 1e3, P_avg_kW=P_avg / 1e3, duty_kW=duty_W / 1e3,
                       pct=100 * P_avg / duty_W)

    # ---------------------------------------------------------------- threshold flops (Eq. 12, sqrt(Q) stored)
    # dB: Q*s2 (4 mult) + sum (3) + trace P (3) + product (1) + sqrt (1) = 12
    # ||Q^1/2 B||_F: 16 mult + 16 squares + 15 add + sqrt = 48;  2 nB dB + dB^2: 4;  gamma *: 1
    # eps0 tr M: 3 add + 1 mult = 4;  max: 1
    V["tau_flops"] = 12 + 48 + 4 + 1 + 4 + 1

    # ---------------------------------------------------------------- Holm adjustment of reported tests
    a = {m: np.array([runs["NOF-E"][str(s)][m] for s in SEEDS]) for m in ("duty", "e1")}
    ps = []
    for k in ("DI", "TR", "TSVD", "NOF"):
        for m in ("duty", "e1"):
            ps.append(wil(a[m], [runs[k][str(s)][m] for s in SEEDS]))
    V["holm1"] = dict(raw_min=min(ps), adj=holm(ps), adj_min=min(holm(ps)))
    t30 = res["stress30_tests"]["offspec"]
    ks = ["DI", "TR", "TSVD", "NOF", "TR-E"]
    adj = holm([t30[k]["p"] for k in ks])
    V["holm2"] = {k: dict(raw=t30[k]["p"], adj=adj[i]) for i, k in enumerate(ks)}

    # ---------------------------------------------------------------- null-space step: truncated vs full-rank cycles
    curves = load("curves.json")
    out = {}
    for kind in ("NOF-E", "NOF"):
        dE = {3: [], 4: []}
        ntr = 0
        for s in SEEDS:
            h = curves[f"{kind}|{s}"]
            uu = np.array(h["u"])
            rk = np.array(h["rank"])
            E = np.array([S.duty_GJh(S.from_norm(x)) for x in uu])
            for k in range(SC["n_ident"] - 1, SC["n_cycles"] - 1):
                if rk[k] < 0:
                    continue
                if rk[k] < 4 and k >= SC["n_ident"]:
                    ntr += 1
                if k + 5 < SC["n_cycles"]:
                    dE[min(int(rk[k]), 4) if rk[k] >= 4 else 3].append(E[k + 5] - E[k])
        out[kind] = dict(trunc_cycles=ntr, dE_trunc=float(np.mean(dE[3])), dE_full=float(np.mean(dE[4])),
                         n_trunc=len(dE[3]), n_full=len(dE[4]))
    V["nullspace"] = out

    # ---------------------------------------------------------------- runs of stage `runs`
    R1 = load("r1_runs.json")
    if R1:
        by = {}
        for o in R1:
            by.setdefault(o["tag"], []).append(o)
        tg = by["tg_nom"]
        V["floor_cycles_NOF-E"] = int(sum(o["m"]["floor_cycles"] for o in tg))
        V["lim_frac_NOF-E"] = float(np.mean([o["m"]["lim_frac"] for o in tg]))
        # check that the instrumented runs reproduce the published runs
        V["repro_max_duty_diff"] = float(max(abs(o["m"]["duty"] - runs["NOF-E"][str(o["seed"])]["duty"]) for o in tg))

        # ---- Section 4.6: matrices of the nominal LOAC-NOF runs
        ratio_bound, ratio_piv, nof_err, tsvd_err, rel_du, rel_du_all = [], [], [], [], [], []
        rank_diff, ncyc = 0, 0
        for o in by["rec_nom"]:
            rec = o["rec"]
            for k, M, g, tau in zip(rec["k"], rec["M"], rec["g"], rec["tau"]):
                if k < SC["n_ident"]:
                    continue
                M, g = np.array(M), np.array(g)
                ncyc += 1
                r, perm, Lr, d, Sres, _ = loac.pivoted_ldl(M, tau)
                Mp, _, _, _, _ = loac.nof_pinv(M, tau, regularize=False)
                ratio_bound.append(np.linalg.norm(Mp, 2) / (c2(r) / d[-1]))
                _, _, _, dall, _, _ = loac.pivoted_ldl(M, 0.0)
                lam = np.linalg.eigvalsh(M)
                ratio_piv.append(dall[-1] / lam[0])
                rt = int(np.sum(lam > tau))
                if rt != r:
                    rank_diff += 1
                P = np.zeros((4, 4))
                P[np.arange(4), perm] = 1.0
                G = P.T @ Lr
                nof_err.append(np.linalg.norm(M - G @ np.diag(d) @ G.T, 2) / np.linalg.norm(M, 2))
                tsvd_err.append((lam[::-1][rt] if rt < 4 else 0.0) / lam[-1])
                du_n = loac.nof_apply(M, tau, g)[0]
                du_t = loac.tsvd_pinv(M, tau)[0] @ g
                rd = np.linalg.norm(du_n - du_t) / max(np.linalg.norm(du_t), 1e-300)
                rel_du_all.append(rd)
                if r < 4 or rt < 4:
                    rel_du.append(rd)
        V["sec46"] = dict(cycles=ncyc, bound_ratio_max=float(np.max(ratio_bound)),
                          bound_ratio_median=float(np.median(ratio_bound)),
                          pivot_over_lammin_max=float(np.max(ratio_piv)),
                          pivot_over_lammin_median=float(np.median(ratio_piv)), rank_diff=rank_diff,
                          nof_err_max=float(np.max(nof_err)), tsvd_err_max=float(np.max(tsvd_err)),
                          rel_du_trunc_median=float(np.median(rel_du)) if rel_du else None,
                          rel_du_trunc_max=float(np.max(rel_du)) if rel_du else None, n_trunc=len(rel_du),
                          rel_du_all_median=float(np.median(rel_du_all)))

        # ---- threshold validation against the finite-difference gain
        Q = np.array(C.CTRL["Q"])
        tv = {}
        for tag in [t for t in by if t.startswith("tg_")]:
            hold, ratio, rel = [], [], []
            for o in by[tag]:
                rec = o["rec"]
                for k, Bh, Bt, dB in zip(rec["k"], rec["Bh"], rec["Bt"], rec["dB"]):
                    if Bt is None:
                        continue
                    Bh, Bt = np.array(Bh), np.array(Bt)
                    err = np.linalg.norm(np.sqrt(Q)[:, None] * (Bh - Bt))
                    hold.append(err <= dB)
                    ratio.append(err / dB)
                    rel.append(np.linalg.norm(Bh - Bt) / max(np.linalg.norm(Bt), 1e-12))
            tv[tag] = dict(hold_pct=100 * float(np.mean(hold)), ratio_median=float(np.median(ratio)),
                           rel_err_median=float(np.median(rel)), n=len(hold))
        V["threshold_validation"] = tv

        # ---- fifty nominal runs
        ext = {k: {} for k in KINDS}
        for o in by["ext40"]:
            ext[o["kind"]][o["seed"]] = o["m"]["offspec"]
        seeds50 = SEEDS + sorted(ext["NOF-E"])
        off = {k: np.array([runs[k][str(s)]["offspec"] if s in SEEDS else ext[k][s] for s in seeds50], float)
               for k in KINDS}
        others = [k for k in KINDS if k != "NOF-E"]
        praw = [wil(off["NOF-E"], off[k]) for k in others]
        padj = holm(praw)
        t5 = {}
        for k in KINDS:
            x = off[k]
            t5[k] = dict(median=float(np.median(x)), min=float(x.min()), max=float(x.max()), mean=float(x.mean()),
                         ci=boot_ci(x), runs_with=int(np.sum(x > 0)))
        for i, k in enumerate(others):
            t5[k]["p_raw"] = praw[i]
            t5[k]["p_holm"] = padj[i]
        V["table5"] = t5
        V["seeds50"] = [min(seeds50[10:]), max(seeds50[10:])]

        # ---- supervisory logic
        sup = {}
        for tag in ("sup_noise4", "sup_UAx2", "sup_nom"):
            ms_ = [o["m"] for o in by[tag]]
            ql = [m["q_lowered_at"] for m in ms_ if m["q_lowered_at"] is not None]
            sup[tag] = dict(n=len(ms_), offspec=ms([m["offspec"] for m in ms_]),
                            offspec_median=float(np.median([m["offspec"] for m in ms_])),
                            max_ppm=float(max(m["max_ppm"] for m in ms_)), duty=ms([m["duty"] for m in ms_]),
                            fb_pct=100 * float(np.mean([m["fb_frac"] for m in ms_])),
                            runs_q_lowered=len(ql),
                            q_lowered_after=float(np.mean(ql)) - SC["n_ident"] if ql else None,
                            runs_above_100=int(sum(m["max_ppm"] > 100 for m in ms_)))
        V["supervisory"] = sup

    # ---------------------------------------------------------------- runs of stage `runs2` and the grids
    G = load("r1_grids.json")
    if G:
        V["grids"] = G
    R2 = load("r1_runs2.json")
    if R2:
        by = {}
        for o in R2:
            by.setdefault(o["tag"], []).append(o)
        rows = {}
        for tag in ("reopt", "upd"):
            mm = [o["m"] for o in by[tag]]
            rows[tag] = {k: ms([m[k] for m in mm]) for k in ("offspec", "max_ppm", "e1", "e2", "duty", "spec_duty",
                                                             "du")}
        V["table4_new"] = rows
        fixed = res["summary"]["FIXED"]["duty"]["mean"]
        nofe = res["summary"]["NOF-E"]["duty"]["mean"]
        V["reopt_share_pct"] = 100 * (fixed - rows["reopt"]["duty"]["mean"]) / (fixed - nofe)
        V["upd_vs_nofe_pct"] = 100 * (nofe - rows["upd"]["duty"]["mean"]) / nofe
        for name in ("N50", "NI"):
            if f"{name}_main" not in by:
                continue
            sw = {}
            for o in by[f"{name}_gamma"]:
                sw.setdefault(o["gamma"], []).append(o["m"])
            gsel = min(sw, key=lambda g: (round(np.mean([m["offspec"] for m in sw[g]]), 6),
                                          np.mean([m["duty"] for m in sw[g]])))
            mm = {}
            for o in by[f"{name}_main"]:
                mm.setdefault(o["kind"], []).append(o["m"])
            summ = {k: dict(duty=float(np.mean([m["duty"] for m in v])),
                            offspec=float(np.mean([m["offspec"] for m in v]))) for k, v in mm.items()}
            fx = summ["FIXED"]["duty"]
            V[name] = dict(gamma=gsel, summary=summ, saving_pct=100 * (fx - summ["NOF-E"]["duty"]) / fx,
                           ranking=sorted(summ, key=lambda k: summ[k]["duty"]))
    with open(os.path.join(DATA, "r1_values.json"), "w") as fh:
        json.dump(V, fh, indent=1)
    print(json.dumps({k: v for k, v in V.items() if k != "grids"}, indent=1))
    if G:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "table"} if isinstance(v, dict) else v
                          for k, v in G.items()}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
