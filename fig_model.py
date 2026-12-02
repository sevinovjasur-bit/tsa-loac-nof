"""Figure 2: cyclic-steady-state behaviour of the bed model and the four output features."""
import numpy as np
import matplotlib.pyplot as plt

import figstyle as FS


def main():
    res = FS.load()
    tr = res["traces"]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5))
    styles = {"opt_fresh": ("#0072B2", "-", "Energy-optimal point, fresh sieve"),
              "opt_aged": ("#D55E00", "--", "Same inputs, aged sieve, 620 ppmv"),
              "fixed_fresh": ("#999999", "-.", "Fixed timer, fresh sieve")}
    ax = axs[0]
    for k, (c, ls, lab) in styles.items():
        T = np.array(tr[k]["Tout_C"])
        t = np.arange(len(T)) * tr[k]["dt_reg_h"]
        ax.plot(t, T, color=c, ls=ls, label=lab)
    d = tr["opt_fresh"]
    y = d["y"]
    T = np.array(d["Tout_C"])
    t = np.arange(len(T)) * d["dt_reg_h"]
    ax.axhline(120, color="#555555", lw=0.5, ls=":")
    ax.plot([y[2]], [120], "o", ms=3.5, color="#0072B2")
    ax.annotate("$y_3$", (y[2], 120), xytext=(y[2] + 0.12, 104), fontsize=7)
    ax.plot([2.5], [y[3]], "s", ms=3.5, color="#0072B2")
    ax.annotate("$y_4$", (2.5, y[3]), xytext=(2.3, y[3] + 8), fontsize=7)
    ax.plot([t[-1]], [y[1]], "^", ms=3.5, color="#0072B2")
    ax.annotate("$y_2$", (t[-1], y[1]), xytext=(t[-1] + 0.08, y[1] + 4), fontsize=7)
    ax.set_xlabel("Time from start of heating (h)")
    ax.set_ylabel("Regeneration outlet temperature ($^\\circ$C)")
    ax.set_xlim(0, None)
    ax.legend(loc="lower right", frameon=False, fontsize=6)
    ax.text(0.02, 0.96, "(a)", transform=ax.transAxes, va="top", fontsize=8)
    ax = axs[1]
    for k, (c, ls, lab) in styles.items():
        p = np.maximum(np.array(tr[k]["prod_ppm"]), 1e-3)
        t = (np.arange(len(p)) + 1) * tr[k]["dt_ads_h"]
        ax.semilogy(t, p, color=c, ls=ls, label=lab)
    ax.axhline(1.0, color="#555555", lw=0.6, ls=":")
    ax.text(0.4, 1.25, "specification 1 ppmv", fontsize=6)
    ax.set_xlabel("Time from start of adsorption (h)")
    ax.set_ylabel("Product water (ppmv)")
    ax.set_ylim(1e-3, 1e2)
    ax.set_xlim(0, None)
    ax.text(0.02, 0.96, "(b)", transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout(w_pad=1.2)
    FS.save(fig, "fig2_model")


if __name__ == "__main__":
    main()

