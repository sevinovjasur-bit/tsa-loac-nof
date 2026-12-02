"""Figure 4: closed-loop trajectories of the first evaluation run."""
import numpy as np
import matplotlib.pyplot as plt

import config as C
import figstyle as FS
import tsa_sim as S


def main():
    res = FS.load()
    cur = FS.load("curves.json")
    seed = res["meta"]["seeds"][0]
    kinds = ["FIXED", "PI", "TR-E", "NOF-E"]
    ystar = res["opt"]["ystar"]
    k = np.arange(C.SCEN["n_cycles"])
    fig, axs = plt.subplots(3, 1, figsize=(6.3, 5.4), sharex=True)
    ax = axs[0]
    for kind in kinds:
        h = cur[f"{kind}|{seed}"]
        ax.semilogy(k, np.maximum(h["prod"], 1e-3), color=FS.COL[kind], ls=FS.LS[kind], label=FS.LABEL[kind],
                    lw=1.1 if kind == "NOF-E" else 0.9)
    ax.axhline(C.PLANT["spec_ppm"], color="#555555", lw=0.6, ls=":")
    ax.axhline(10 ** ystar[0], color="#555555", lw=0.5, ls="--")
    ax.set_ylabel("Product water (ppmv)")
    ax.set_ylim(1e-3, 1e1)
    ax.legend(ncol=4, frameon=False, loc="upper center", fontsize=6.5, bbox_to_anchor=(0.5, 1.22))
    ax.text(0.005, 0.95, "(a)", transform=ax.transAxes, va="top", fontsize=8)
    ax = axs[1]
    for kind in kinds:
        h = cur[f"{kind}|{seed}"]
        duty = np.array(h["heat"]) / np.array(h["dur"]) / 1e9
        ax.plot(k, duty, color=FS.COL[kind], ls=FS.LS[kind], lw=1.1 if kind == "NOF-E" else 0.9)
    ax.set_ylabel("Heater duty (GJ/h)")
    ax.text(0.005, 0.95, "(b)", transform=ax.transAxes, va="top", fontsize=8)
    ax = axs[2]
    h = cur[f"NOF-E|{seed}"]
    u = S.from_norm(np.array(h["u"]))
    lab = ["$t_{ads}$ (h)", "$F_r$ (kg/s) $\\times$10", "$(T_r-200)$ ($^\\circ$C)/5", "$t_h$ (h)"]
    scale = [(0, 1), (0, 10), (200, 0.2), (0, 1)]
    cols = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]
    for j in range(4):
        ax.plot(k, (u[:, j] - scale[j][0]) * scale[j][1], color=cols[j], label=lab[j])
    ax.set_ylabel("LOAC-NOF-E inputs")
    ax.set_xlabel("Half-cycle $k$")
    ax.legend(ncol=4, frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.text(0.005, 0.95, "(c)", transform=ax.transAxes, va="top", fontsize=8)
    for ax in axs:
        ax.axvspan(0, C.SCEN["n_ident"] - 0.5, color="#EEEEEE", lw=0)
        for kk, _ in C.SCEN["feed_steps"][1:]:
            ax.axvline(kk, color="#BBBBBB", lw=0.5)
        ax.set_xlim(0, C.SCEN["n_cycles"] - 1)
    fig.tight_layout(h_pad=1.6)
    FS.save(fig, "fig4_closedloop")


if __name__ == "__main__":
    main()


