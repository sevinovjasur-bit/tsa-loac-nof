"""Figure 5: tuning sweeps (4 tuning seeds per point) of gamma (LOAC-NOF) and rho (LOAC-TR)."""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as FS


def series(sw, keys, metric):
    m = np.array([sw[k][metric]["mean"] for k in keys])
    lo = np.array([sw[k][metric]["min"] for k in keys])
    hi = np.array([sw[k][metric]["max"] for k in keys])
    return m, lo, hi


def main():
    res = FS.load()
    sw = res["tuning"]["sweeps"]
    sel = res["tuning"]["selected"]
    gk = sorted(sw["gamma"].keys(), key=float)
    rk = sorted(sw["rho"].keys(), key=float)
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.3))
    panels = [(axs[0], "duty", "Heater duty (GJ/h)", "(a)"), (axs[1], "e2", "Mean $|y_2-y_2^*|$ ($^\\circ$C)", "(b)"),
              (axs[2], "du", "Mean $\\|\\Delta\\bar u\\|_2$", "(c)")]
    for ax, metric, ylab, lab in panels:
        for keys, d, kind, name, pkey in [(gk, sw["gamma"], "NOF", "LOAC-NOF vs $\\gamma$", "gamma"),
                                          (rk, sw["rho"], "TR", "LOAC-TR vs $\\rho$", "rho")]:
            x = np.array([float(k) for k in keys])
            m, lo, hi = series(d, keys, metric)
            ax.errorbar(x, m, yerr=[m - lo, hi - m], color=FS.COL[kind], marker="o" if kind == "NOF" else "s",
                        ms=2.8, lw=0.9, capsize=1.5, label=name)
            i = int(np.argmin(np.abs(x - sel[pkey])))
            ax.plot(x[i], m[i], marker="o" if kind == "NOF" else "s", ms=6, mfc="none", mec=FS.COL[kind], mew=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("$\\gamma$ or $\\rho$")
        ax.set_ylabel(ylab)
        ax.set_title(lab, fontsize=8, loc="left")
    axs[0].legend(frameon=False, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(w_pad=0.8)
    FS.save(fig, "fig5_sweep")


if __name__ == "__main__":
    main()


