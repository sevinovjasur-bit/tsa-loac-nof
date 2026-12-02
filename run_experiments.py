"""Run every computation reported in the paper and write data/results.json, runs.json, curves.json.

Protocol (work/DECISIONS.md, D7): tuning sweeps on seeds 101-104, selection rule (minimum mean off-spec
cycles, ties broken by the lowest heater duty), evaluation on 10 independent seeds, Q-scale test and two
stress tests.  Usage:  python run_experiments.py   (about 15 min on 8 cores)
"""
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats

import closed_loop as CL
import config as C
import loac
import tsa_sim as S

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SEEDS = [C.SCEN["seed0"] + i for i in range(C.SCEN["n_runs"])]
TUNE_SEEDS = [101, 102, 103, 104]
RHO_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
GAMMA_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
ETA_GRID = [0.01, 0.03, 0.1, 0.2, 0.3]
W_GRID = [0.03, 0.1, 0.3, 1.0]
PI_KP = [0.05, 0.10, 0.20]
PI_KI = [0.025, 0.05, 0.10]
GAMMA_EXT = [1e-4, 3e-4]
EXTRA_SEEDS = [C.SCEN["seed0"] + 100 + i for i in range(20)]
MISMATCH = {"UAx0.5": dict(UA=300.0), "UAx2": dict(UA=1200.0), "kyx0.75": dict(ky=0.75 * C.PLANT["ky"])}
KEYS = ["offspec", "max_ppm", "e1", "e2", "e3", "e4", "duty", "spec_duty", "du"]


def _task(args):
    tag, kind, seed, ystar, kw = args
    h = CL.run(kind, seed, ystar, **kw)
    return tag, kind, seed, kw, CL.metrics(h, ystar), {k: v.tolist() for k, v in h.items()}


def run_tasks(pool, tasks, t0, label):
    out = []
    for i, o in enumerate(pool.imap_unordered(_task, tasks)):
        out.append(o)
    print(label, len(tasks), "runs", round(time.time() - t0), "s", flush=True)
    return out


def summarize(vals):
    v = np.asarray(vals, float)
    n = len(v)
    m = float(v.mean())
    s = float(v.std(ddof=1)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)) if n > 1 else 0.0
    return dict(mean=m, std=s, ci95=[m - h, m + h], min=float(v.min()), max=float(v.max()), n=n)


def summarize_runs(runs):
    entry = {k: summarize([r[k] for r in runs]) for k in KEYS}
    entry["offspec_total"] = int(sum(r["offspec"] for r in runs))
    entry["runs_with_offspec"] = int(sum(r["offspec"] > 0 for r in runs))
    rc = {}
    for r in runs:
        for kk, vv in r.get("rank_counts", {}).items():
            rc[str(kk)] = rc.get(str(kk), 0) + vv
    if rc:
        entry["rank_counts"] = rc
    return entry


def select(sweep):
    """Selection rule: minimum mean off-spec cycles, ties broken by the lowest mean heater duty."""
    return min(sweep, key=lambda p: (round(sweep[p]["offspec"]["mean"], 6), sweep[p]["duty"]["mean"]))


def gain_analysis(bed, label, u, yin, cap, mt):
    B, y0, _ = S.gain_matrix(bed, u, yin, cap, mt)
    U, sv, Vt = np.linalg.svd(B)
    Qd = np.array(C.CTRL["Q"])
    Bq = np.sqrt(Qd)[:, None] * B
    M = Bq.T @ Bq
    sgn = 1.0 if Vt[-1][2] >= 0 else -1.0
    with np.errstate(divide="ignore"):
        kap = float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else None
        kapM = float(np.linalg.cond(M)) if sv[-1] > 1e-12 else None
    return dict(label=label, u=list(map(float, u)), y=y0.tolist(), B=B.tolist(), sv=sv.tolist(), kappa=kap,
                kappa_M=kapM, v_min=(sgn * Vt[-1]).tolist(), u_min=(sgn * U[:, -1]).tolist())


def prop_checks(rng, n_trials=2000):
    """Numerical check of Propositions 1, 2 and 4 on random positive semi-definite matrices (n = 4)."""
    e1, e2, e4 = [], [], []
    n = 4
    for _ in range(n_trials):
        r = int(rng.integers(1, 5))
        F = rng.standard_normal((n, r)) * (10.0 ** rng.uniform(-1, 1, r))
        M = F @ F.T
        # numerical rank decided with the same relative cut-off in both computations
        Mp, Pg, rk, d, fl = loac.nof_pinv(M, 1e-9 * np.trace(M), regularize=False)
        ref = np.linalg.pinv(M, rcond=1e-9, hermitian=True)
        if rk != np.linalg.matrix_rank(M, rtol=1e-9):
            continue
        e1.append(np.linalg.norm(Mp - ref) / np.linalg.norm(ref))
        A = M + (1e-3 * rng.standard_normal()) ** 2 * np.eye(n)
        tau = float(np.diag(A).max() * 10.0 ** rng.uniform(-4, -1))
        rr, perm, Lr, dd, Sres, _ = loac.pivoted_ldl(A, tau)
        P = np.zeros((n, n))
        P[np.arange(n), perm] = 1.0
        G = P.T @ Lr
        err = np.linalg.norm(A - G @ np.diag(dd) @ G.T, 2)
        e2.append(err / ((n - rr) * tau) if rr < n else 0.0)
        c = 10.0 ** rng.uniform(-2, 2)
        g = rng.standard_normal(n)
        m1, _, _, _, _ = loac.nof_pinv(A, tau)
        m2, _, _, _, _ = loac.nof_pinv(c * A, c * tau)
        e4.append(np.linalg.norm(m1 @ g - m2 @ (c * g)) / max(np.linalg.norm(m1 @ g), 1e-300))
    return dict(prop1_max_rel_err=float(np.max(e1)), prop2_max_ratio=float(np.max(e2)),
                prop4_max_rel_err=float(np.max(e4)), trials=len(e1))


def flop_timing():
    """Flop count of the NOF control-law computation (counted in code) and CPU time per call."""
    rng = np.random.default_rng(7)
    B = rng.standard_normal((4, 4))
    B[:, 3] = B[:, 2] * 0.98 + 0.02 * rng.standard_normal(4)
    M = B.T @ B
    g = rng.standard_normal(4)
    grad = np.abs(rng.standard_normal(4))
    out = {}
    _, _, _, d_all, _, _ = loac.pivoted_ldl(M, 0.0)
    max_dev = 0.0
    for r_target in (1, 2, 3, 4):
        tt = 1e-12 if r_target == 4 else float(np.sqrt(d_all[r_target] * d_all[r_target - 1]))
        r, _, _, _, _, fl = loac.pivoted_ldl(M, tt)
        du0, rk, d, fl_law = loac.nof_apply(M, tt, g)
        du1, rk1, d1, fl_full = loac.nof_apply(M, tt, g, grad, 0.1)
        Mp, Pg, rk2, _, _ = loac.nof_pinv(M, tt)
        ref = Mp @ g - 0.1 * (np.eye(4) - Pg) @ (grad / np.linalg.norm(grad))
        max_dev = max(max_dev, float(np.linalg.norm(du1 - ref) / np.linalg.norm(ref)))
        assert r == r_target == rk == rk1 == rk2
        out[str(r_target)] = dict(tau=tt, flops_ldl=int(fl), flops_law=int(fl_law), flops_total=int(fl_full))
    out["matrix_vs_vector_max_rel_dev"] = max_dev
    out["svd_flops_estimate"] = 9 * 4 ** 3
    return out


def main():
    t0 = time.time()
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "grid_opt.json")) as fh:
        grid = json.load(fh)
    bed = S.TSABed()
    u_opt = grid["u"]
    _, ystar, _ = S.css(bed, u_opt, C.PLANT["y_feed_ppm"])
    ystar = ystar.tolist()
    table = np.array(grid["table"], float)
    res = dict(meta=dict(config=dict(plant=C.PLANT, scen=C.SCEN, ctrl=C.CTRL, u_test=C.U_TEST,
                                    u_fixed=C.U_FIXED, prbs=C.PRBS_AMP, dither=C.DITHER),
                         seeds=SEEDS, tune_seeds=TUNE_SEEDS))
    order = np.argsort(np.where(np.isnan(table[:, 4]), np.inf, table[:, 4]))
    res["opt"] = dict(u=u_opt, duty=S.duty_GJh(u_opt), ystar=ystar, n_grid=1224, n_evaluated=len(table),
                      n_feasible=int(np.sum(~np.isnan(table[:, 4]))),
                      top10_duty=[float(table[i, 4]) for i in order[:10]],
                      top10=[table[i].tolist() for i in order[:10]])
    res["fixed_point"] = dict(u=C.U_FIXED, duty=S.duty_GJh(C.U_FIXED))
    res["test_point"] = dict(u=C.U_TEST, duty=S.duty_GJh(C.U_TEST))
    # ---- gain matrices
    res["gain"] = [
        gain_analysis(bed, "opt_fresh", u_opt, 500.0, 1.0, 1.0),
        gain_analysis(bed, "opt_aged", u_opt, 620.0, 1 - C.SCEN["cap_loss_end"], 1 - C.SCEN["mt_loss_end"]),
        gain_analysis(bed, "test_fresh", C.U_TEST, 500.0, 1.0, 1.0),
        gain_analysis(bed, "fixed_fresh", C.U_FIXED, 500.0, 1.0, 1.0),
    ]
    # ---- model traces at the cyclic steady state (Figure 2)
    traces = {}
    for lab, u, yin, cap, mt in [("opt_fresh", u_opt, 500.0, 1.0, 1.0),
                                 ("opt_aged", u_opt, 620.0, 1 - C.SCEN["cap_loss_end"], 1 - C.SCEN["mt_loss_end"]),
                                 ("fixed_fresh", C.U_FIXED, 500.0, 1.0, 1.0)]:
        q, yy, ax = S.css(bed, u, yin, cap, mt)
        traces[lab] = dict(u=list(map(float, u)), y=yy.tolist(), Tout_C=(ax["Tout"] - 273.15).tolist(),
                           dt_reg_h=C.PLANT["dt_reg"] / 3600.0, prod_ppm=(ax["yout"] * 1e6).tolist(),
                           dt_ads_h=C.PLANT["dt_ads"] / 3600.0, water_regen_mol=ax["water_regen_mol"],
                           water_removed_mol=ax["water_removed_mol"])
    res["traces"] = traces
    # discretization check (review m1): cyclic steady state at u* with N = 50 cells
    p50 = dict(C.PLANT)
    p50["N"] = 50
    _, y50, _ = S.css(S.TSABed(p50), u_opt, 500.0)
    res["n50"] = dict(y=y50.tolist(), y25=traces["opt_fresh"]["y"])
    print("model analysis done", round(time.time() - t0), flush=True)
    with Pool(8) as pool:
        # ---- stage 1: tuning sweeps
        tasks = [("rho", "TR", s, ystar, dict(rho=r)) for r in RHO_GRID for s in TUNE_SEEDS]
        tasks += [("gamma", "NOF", s, ystar, dict(gamma=g)) for g in GAMMA_GRID for s in TUNE_SEEDS]
        out = run_tasks(pool, tasks, t0, "tuning stage 1")
        tune = dict(rho={}, gamma={}, eta={}, w={})
        for tag, kind, seed, kw, m, h in out:
            p = str(kw[tag])
            tune[tag].setdefault(p, []).append(m)
        tune = {k: {p: summarize_runs(v) for p, v in d.items()} for k, d in tune.items()}
        rho = float(select(tune["rho"]))
        gamma = float(select(tune["gamma"]))
        tasks = [("eta", "NOF-E", s, ystar, dict(gamma=gamma, eta=e)) for e in ETA_GRID for s in TUNE_SEEDS]
        tasks += [("w", "TR-E", s, ystar, dict(rho=rho, w_energy=w)) for w in W_GRID for s in TUNE_SEEDS]
        out = run_tasks(pool, tasks, t0, "tuning stage 2")
        raw = dict(eta={}, w={})
        for tag, kind, seed, kw, m, h in out:
            key = "eta" if tag == "eta" else "w"
            p = str(kw["eta"] if tag == "eta" else kw["w_energy"])
            raw[key].setdefault(p, []).append(m)
        tune["eta"] = {p: summarize_runs(v) for p, v in raw["eta"].items()}
        tune["w"] = {p: summarize_runs(v) for p, v in raw["w"].items()}
        eta = float(select(tune["eta"]))
        w = float(select(tune["w"]))
        # ---- PI gains by the same rule (review M4) and gamma below the grid (review M3, sensitivity only)
        tasks = [("pi", "PI", s, ystar, dict(pi_gains=(kp, ki))) for kp in PI_KP for ki in PI_KI for s in TUNE_SEEDS]
        tasks += [("gext", "NOF", s, ystar, dict(gamma=g)) for g in GAMMA_EXT for s in TUNE_SEEDS]
        out = run_tasks(pool, tasks, t0, "tuning stage 3")
        raw = dict(pi={}, gext={})
        for tag, kind, seed, kw, m, h in out:
            p = (f"{kw['pi_gains'][0]:g},{kw['pi_gains'][1]:g}" if tag == "pi" else str(kw["gamma"]))
            raw[tag].setdefault(p, []).append(m)
        tune["pi"] = {p: summarize_runs(v) for p, v in raw["pi"].items()}
        tune["gamma_ext"] = {p: summarize_runs(v) for p, v in raw["gext"].items()}
        pi_sel = [float(x) for x in select(tune["pi"]).split(",")]
        sel = dict(rho=rho, gamma=gamma, eta=eta, w_energy=w, pi_kp=pi_sel[0], pi_ki=pi_sel[1])
        res["tuning"] = dict(selected=sel, sweeps=tune, rule="min mean off-spec, ties by min duty")
        print("selected", sel, flush=True)
        KW = {"FIXED": {}, "PI": dict(pi_gains=tuple(pi_sel)), "DI": {}, "TR": dict(rho=rho),
              "TSVD": dict(gamma=gamma), "NOF": dict(gamma=gamma), "TR-E": dict(rho=rho, w_energy=w),
              "NOF-E": dict(gamma=gamma, eta=eta)}
        # ---- stage 2: evaluation, Q-scale test, stress tests
        tasks = [("main", k, s, ystar, KW[k]) for k in CL.CTRL_KINDS for s in SEEDS]
        sw = SEEDS[:C.SWEEP_RUNS]
        for c in (0.1, 10.0):
            tasks += [(f"q{c:g}", k, s, ystar, dict(KW[k], Q=[c * x for x in C.CTRL["Q"]]))
                      for k in ("NOF", "TR") for s in sw]
        lo = ["DI", "TR", "TSVD", "NOF", "TR-E", "NOF-E"]
        tasks += [("noise4", k, s, ystar, dict(KW[k], noise_mult=4.0)) for k in lo for s in SEEDS]
        tasks += [("nodither", k, s, ystar, dict(KW[k], use_dither=False)) for k in lo for s in SEEDS]
        # review M2: S1 on 20 further sequences (30 in total); review M1: plant mismatch
        tasks += [("noise4", k, s, ystar, dict(KW[k], noise_mult=4.0)) for k in lo for s in EXTRA_SEEDS]
        for name, pl in MISMATCH.items():
            tasks += [(f"mm_{name}", k, s, ystar, dict(KW[k], plant=pl)) for k in CL.CTRL_KINDS for s in SEEDS]
        out = run_tasks(pool, tasks, t0, "evaluation")
    main_runs = {k: {} for k in CL.CTRL_KINDS}
    hists = {}
    qscale = {}
    stress = dict(noise4={}, nodither={})
    mism = {}
    for tag, kind, seed, kw, m, h in out:
        if tag == "main":
            main_runs[kind][seed] = m
            hists[(kind, seed)] = h
        elif tag.startswith("q"):
            qscale.setdefault(kind, {}).setdefault(tag[1:], {})[seed] = m
        elif tag.startswith("mm_"):
            mism.setdefault(tag[3:], {}).setdefault(kind, {})[seed] = m
        else:
            stress[tag].setdefault(kind, {})[seed] = m
    # S1 with 30 sequences
    all30 = SEEDS + EXTRA_SEEDS
    res["stress30"] = {k: summarize_runs([stress["noise4"][k][s] for s in all30]) for k in stress["noise4"]}
    t30 = {}
    for metric in ("offspec", "max_ppm", "duty"):
        t30[metric] = {}
        a = np.array([stress["noise4"]["NOF-E"][s][metric] for s in all30], float)
        for kind in stress["noise4"]:
            if kind == "NOF-E":
                continue
            b = np.array([stress["noise4"][kind][s][metric] for s in all30], float)
            p = 1.0 if np.allclose(a - b, 0) else float(stats.wilcoxon(a, b).pvalue)
            t30[metric][kind] = dict(p=p, mean_diff=float((a - b).mean()), n_neg=int(np.sum(a < b)),
                                     n_pos=int(np.sum(a > b)))
    res["stress30_tests"] = t30
    res["stress30_breakthrough_runs"] = {k: int(sum(stress["noise4"][k][s]["max_ppm"] > 100 for s in all30))
                                         for k in stress["noise4"]}
    res["mismatch"] = {name: {k: summarize_runs([d[s] for s in SEEDS]) for k, d in v.items()}
                       for name, v in mism.items()}
    res["mismatch_def"] = MISMATCH
    # restrict the stress summary to the ten evaluation sequences for Table 8
    stress = {t: {k: {s: d[s] for s in SEEDS} for k, d in v.items()} for t, v in stress.items()}
    for kind in ("NOF", "TR"):
        qscale[kind]["1"] = {s: main_runs[kind][s] for s in sw}
    res["qscale"] = {k: {c: summarize_runs(list(d.values())) for c, d in v.items()} for k, v in qscale.items()}
    res["qscale_max_abs_diff"] = {
        k: {m: float(max(abs(qscale[k][c][s][m] - qscale[k]["1"][s][m]) for c in ("0.1", "10") for s in sw))
            for m in ("duty", "e1", "e2", "du")} for k in ("NOF", "TR")}
    res["stress"] = {t: {k: summarize_runs([d[s] for s in SEEDS]) for k, d in v.items()} for t, v in stress.items()}
    # ---- summaries of the main study
    summ = {}
    for kind in CL.CTRL_KINDS:
        summ[kind] = summarize_runs([main_runs[kind][s] for s in SEEDS])
        summ[kind]["cycles_total"] = int(len(SEEDS) * (C.SCEN["n_cycles"] - C.SCEN["n_ident"]))
    res["summary"] = summ
    di_max = [main_runs["DI"][s]["max_ppm"] for s in SEEDS]
    res["fig4_seed"] = int(SEEDS[int(np.argmax(di_max))])
    res["fig4_run_index"] = int(np.argmax(di_max)) + 1
    # paired two-sided Wilcoxon signed-rank tests of NOF-E against the other controllers
    tests = {}
    for metric in ["duty", "e1", "e2", "max_ppm", "offspec"]:
        tests[metric] = {}
        a = np.array([main_runs["NOF-E"][s][metric] for s in SEEDS], float)
        for kind in CL.CTRL_KINDS:
            if kind == "NOF-E":
                continue
            b = np.array([main_runs[kind][s][metric] for s in SEEDS], float)
            d = a - b
            p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
            tests[metric][kind] = dict(p=p, mean_diff=float(d.mean()), n_neg=int(np.sum(d < 0)),
                                       n_pos=int(np.sum(d > 0)))
    # NOF vs TSVD, and TR-E vs NOF-E (paired)
    for a_k, b_k in (("NOF", "TSVD"), ("TR-E", "NOF-E"), ("NOF-E", "NOF")):
        tests[f"{a_k}_vs_{b_k}"] = {}
        for metric in ("duty", "e1", "e2"):
            a = np.array([main_runs[a_k][s][metric] for s in SEEDS])
            b = np.array([main_runs[b_k][s][metric] for s in SEEDS])
            p = 1.0 if np.allclose(a - b, 0) else float(stats.wilcoxon(a, b).pvalue)
            tests[f"{a_k}_vs_{b_k}"][metric] = dict(p=p, mean_diff=float((a - b).mean()),
                                                    max_abs_diff=float(np.max(np.abs(a - b))))
    for t, v in stress.items():
        tests[f"stress_{t}"] = {}
        for metric in ("offspec", "max_ppm", "duty"):
            tests[f"stress_{t}"][metric] = {}
            a = np.array([v["NOF-E"][s][metric] for s in SEEDS], float)
            for kind in v:
                if kind == "NOF-E":
                    continue
                b = np.array([v[kind][s][metric] for s in SEEDS], float)
                p = 1.0 if np.allclose(a - b, 0) else float(stats.wilcoxon(a, b).pvalue)
                tests[f"stress_{t}"][metric][kind] = dict(p=p, mean_diff=float((a - b).mean()),
                                                          n_neg=int(np.sum(a < b)), n_pos=int(np.sum(a > b)))
    res["tests"] = tests
    res["prop_checks"] = prop_checks(np.random.default_rng(11))
    res["cost"] = flop_timing()
    t1 = time.perf_counter()
    q = np.zeros(bed.N)
    for _ in range(20):
        q, _, _ = bed.cycle(q, u_opt, 500.0)
    res["plant_cycle_s"] = (time.perf_counter() - t1) / 20
    res["runtime_s"] = time.time() - t0
    with open(os.path.join(DATA, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(DATA, "runs.json"), "w") as fh:
        json.dump({k: {str(s): v for s, v in d.items()} for k, d in main_runs.items()}, fh, indent=1)
    curves = {f"{k}|{s}": hists[(k, s)] for k in CL.CTRL_KINDS for s in SEEDS}
    with open(os.path.join(DATA, "curves.json"), "w") as fh:
        json.dump(curves, fh)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()


