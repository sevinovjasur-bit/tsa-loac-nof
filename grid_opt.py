"""Energy-optimal steady operating point of the fresh bed (Section 6.1).

For every (F_r, T_r, t_h) on a grid, the longest adsorption time that keeps the cyclic-steady-state
product water at or below 0.1 ppmv (y1 <= -1) is found by bisection; the point with the smallest heater
duty E(u) is returned.
"""
import itertools
from multiprocessing import Pool

import numpy as np

import config as C
import tsa_sim as S

F_GRID = np.round(np.arange(0.40, 1.2001, 0.05), 3)
T_GRID = np.arange(220.0, 290.01, 10.0)
TH_GRID = np.arange(3.0, 7.001, 0.5)
Y1_MAX = -1.0


def _best_tads(args):
    F, T, th = args
    bed = S.TSABed()
    lo = max(C.U_MIN[0], th + C.PLANT["t_cool"] + C.PLANT["t_switch"])
    hi = C.U_MAX[0]
    q0 = None

    def y1(t):
        nonlocal q0
        q, y, _ = S.css(bed, [t, F, T, th], C.PLANT["y_feed_ppm"], q0=q0, n=80, tol=1e-5)
        q0 = q
        return y[0]

    if y1(lo) > Y1_MAX:
        return (F, T, th, np.nan, np.nan)
    if y1(hi) <= Y1_MAX:
        t = hi
    else:
        a, b = lo, hi
        for _ in range(8):           # resolution 16 h / 2^8 = 0.06 h
            m = 0.5 * (a + b)
            if y1(m) <= Y1_MAX:
                a = m
            else:
                b = m
        t = a
    return (F, T, th, t, S.duty_GJh([t, F, T, th]))


def search(processes=8):
    """Branch-and-bound over the grid: E(u) decreases with t_ads, so E at t_ads = 24 h is a lower bound
    for a given (F_r, T_r, t_h). Combinations are evaluated in order of this bound, in parallel batches,
    and a combination is skipped once its bound exceeds the best feasible duty found so far."""
    combos = list(itertools.product(F_GRID, T_GRID, TH_GRID))
    lb = [S.duty_GJh([C.U_MAX[0], F, T, th]) for F, T, th in combos]
    order = np.argsort(lb)
    best = np.inf
    rows = []
    n_eval = 0
    with Pool(processes) as pool:
        i = 0
        while i < len(order):
            batch = [combos[j] for j in order[i:i + processes] if lb[j] < best]
            if not batch:
                break
            for row in pool.map(_best_tads, batch):
                rows.append(row)
                if not np.isnan(row[4]):
                    best = min(best, row[4])
            n_eval += len(batch)
            i += processes
            print("evaluated", n_eval, "best", best, flush=True)
    print("pruned", len(combos) - n_eval, "of", len(combos))
    rows = np.array(rows, float)
    ok = ~np.isnan(rows[:, 4])
    i = np.nanargmin(np.where(ok, rows[:, 4], np.inf))
    F, T, th, t, E = rows[i]
    return dict(u=[float(t), float(F), float(T), float(th)], duty=float(E), table=rows.tolist())


if __name__ == "__main__":
    import json
    import sys
    import time
    t0 = time.time()
    if len(sys.argv) > 1 and sys.argv[1] == "T270":
        # restricted search with the heater outlet temperature capped at 270 degC (review comment M6)
        T_GRID = np.array([270.0])
        r = search()
        print("capped optimum", r["u"], "duty", r["duty"], "time", time.time() - t0)
        with open("data/grid_opt_T270.json", "w") as fh:
            json.dump(r, fh)
        sys.exit(0)
    r = search()
    print("optimum", r["u"], "duty", r["duty"], "time", time.time() - t0)
    rows = np.array(r["table"])
    order = np.argsort(rows[:, 4])
    for i in order[:12]:
        print(np.round(rows[i], 3))
    with open("data/grid_opt.json", "w") as fh:
        json.dump(r, fh)

