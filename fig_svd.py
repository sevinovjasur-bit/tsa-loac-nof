"""Figure 3: singular values of the scaled gain matrices and the weakest input direction."""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as FS

LAB = {"opt_fresh": "Energy-optimal point, fresh", "opt_aged": "Energy-optimal point, aged, 620 ppmv",
       "test_fresh": "Test point, fresh"}
COLS = {"opt_fresh": "#0072B2", "opt_aged": "#D55E00", "test_fresh": "#009E73"}


def main():
    res = FS.load()
    g = [x for x in res["gain"] if x["label"] in LAB]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.4))
    w = 0.26
    x = np.arange(4)
    ax = axs[0]
    for i, gi in enumerate(g):
        ax.bar(x + (i - 1) * w, gi["sv"], w, color=COLS[gi["label"]], label=LAB[gi["label"]])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["$\\sigma_1$", "$\\sigma_2$", "$\\sigma_3$", "$\\sigma_4$"])
    ax.set_ylabel("Singular value of scaled $\\mathbf{B}$")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.text(0.02, 0.96, "(a)", transform=ax.transAxes, va="top", fontsize=8)
    ax = axs[1]
    for i, gi in enumerate(g):
        ax.bar(x + (i - 1) * w, gi["v_min"], w, color=COLS[gi["label"]])
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["$t_{ads}$", "$F_r$", "$T_r$", "$t_h$"])
    ax.set_ylabel("Component of $\\mathbf{v}_4$")
    ax.set_ylim(-1, 1)
    ax.text(0.02, 0.96, "(b)", transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout(w_pad=1.2)
    FS.save(fig, "fig3_svd")


if __name__ == "__main__":
    main()
