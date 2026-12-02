"""Figure 1: structural and functional scheme of the adaptive control system (three layers)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import figstyle as FS

FS_TXT = 5.6
INK = "#333333"


def box(ax, x0, x1, y0, y1, text, fc="#FFFFFF", fs=FS_TXT):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.0,rounding_size=0.08",
                                fc=fc, ec=INK, lw=0.6))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.2)


def path(ax, pts, arrow=True, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=INK, lw=0.6, ls=ls, solid_capstyle="butt")
    if arrow:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ax.annotate("", xy=(x1, y1), xytext=(x0 + 0.7 * (x1 - x0), y0 + 0.7 * (y1 - y0)),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))


def label(ax, x, y, s, ha="left"):
    ax.text(x, y, s, fontsize=FS_TXT - 0.3, ha=ha, va="center", color="#222222")


def main():
    fig, ax = plt.subplots(figsize=(6.3, 4.7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    for y0, y1, lab, c in [(6.3, 9.15, "Supervisory layer", "#FBE9DF"),
                           (3.4, 6.2, "Basic control layer (DCS)", "#E3F0F8"),
                           (0.0, 3.3, "Field layer (TSA unit)", "#EAF4EC")]:
        ax.add_patch(FancyBboxPatch((0.05, y0), 11.9, y1 - y0, boxstyle="round,pad=0.0,rounding_size=0.1",
                                    fc=c, ec="none"))
        ax.text(0.4, (y0 + y1) / 2, lab, rotation=90, fontsize=FS_TXT + 0.4, style="italic", ha="center",
                va="center")
    # supervisory layer (PLC function block, once per half-cycle)
    box(ax, 1.3, 3.6, 7.85, 8.8, "Feature extraction:\n$y(k)$ from the historian")
    box(ax, 4.1, 6.4, 7.85, 8.8, "Recursive identification:\n$\\hat B$, $P$, $\\hat s^{2}$ (RLS)", fs=5.1)
    box(ax, 6.9, 9.2, 7.85, 8.8, "Threshold $\\tau_k$; pivoted $LDL^{\\mathsf{T}}$;\nskeleton pseudo-inverse", fs=5.1)
    box(ax, 6.9, 9.2, 6.5, 7.45, "Increment $\\Delta\\bar u$ and\nnull-space energy step")
    box(ax, 4.1, 6.4, 6.5, 7.45, "Rate, box and schedule\nlimits; watchdog", fs=5.1)
    box(ax, 9.8, 11.85, 7.2, 8.8, "Settings:\nsetpoints $y^{*}$,\nweights $Q$,\nconstant $\\gamma$")
    path(ax, [(3.6, 8.32), (4.1, 8.32)])
    path(ax, [(6.4, 8.32), (6.9, 8.32)])
    path(ax, [(8.05, 7.85), (8.05, 7.45)])
    path(ax, [(6.9, 6.97), (6.4, 6.97)])
    path(ax, [(9.8, 8.0), (9.2, 8.0)])
    ax.text(1.3, 9.0, "PLC function block, executed once per half-cycle", fontsize=FS_TXT - 0.3, va="center",
            style="italic")
    # basic control layer
    box(ax, 1.3, 3.4, 3.8, 4.8, "Step sequencer and\nbed-switching timer")
    box(ax, 3.8, 5.9, 3.8, 4.8, "TIC: heater outlet\ntemperature")
    box(ax, 6.3, 8.4, 3.8, 4.8, "FIC: regeneration\ngas flow")
    box(ax, 8.9, 11.85, 3.8, 4.8, "Historian; interlocks;\nfallback fixed schedule")
    path(ax, [(5.25, 6.5), (5.25, 5.45)], arrow=False)
    path(ax, [(2.35, 5.45), (7.35, 5.45)], arrow=False)
    path(ax, [(2.35, 5.45), (2.35, 4.8)])
    path(ax, [(4.85, 5.45), (4.85, 4.8)])
    path(ax, [(7.35, 5.45), (7.35, 4.8)])
    label(ax, 2.45, 5.1, "$t_{ads}(k{+}1)$, $t_h(k{+}1)$")
    label(ax, 4.95, 5.1, "$T_r(k{+}1)$")
    label(ax, 7.45, 5.1, "$F_r(k{+}1)$")
    path(ax, [(10.4, 4.8), (10.4, 5.95), (0.95, 5.95), (0.95, 8.32), (1.3, 8.32)], ls="--")
    label(ax, 10.3, 5.7, "product water, outlet-temperature trace", ha="right")
    # field layer
    box(ax, 1.3, 2.6, 0.45, 2.55, "Bed A\nadsorption\n6.0 MPa")
    box(ax, 3.1, 4.4, 0.45, 2.55, "Bed B\nheating and\ncooling\n2.0 MPa")
    box(ax, 4.9, 6.2, 1.65, 2.45, "Heater")
    box(ax, 6.6, 7.9, 1.65, 2.45, "Flow valve")
    box(ax, 8.9, 10.25, 1.6, 2.55, "Moisture\nanalyser")
    box(ax, 10.5, 11.85, 1.6, 2.55, "Regeneration\noutlet thermo-\ncouple", fs=5.0)
    path(ax, [(0.75, 1.0), (1.3, 1.0)])
    label(ax, 0.62, 1.3, "wet feed")
    path(ax, [(1.95, 2.55), (1.95, 2.9), (8.6, 2.9), (8.6, 2.1), (8.9, 2.1)])
    label(ax, 5.0, 3.08, "dry gas", ha="center")
    path(ax, [(8.55, 1.95), (7.9, 1.95)])
    label(ax, 8.62, 1.4, "regeneration\ngas")
    path(ax, [(6.6, 2.05), (6.2, 2.05)])
    path(ax, [(4.9, 2.05), (4.4, 2.05)])
    path(ax, [(3.75, 0.45), (3.75, 0.2), (11.18, 0.2), (11.18, 1.6)])
    label(ax, 7.4, 0.36, "spent regeneration gas", ha="center")
    path(ax, [(9.57, 2.55), (9.57, 3.8)])
    path(ax, [(11.18, 2.55), (11.18, 3.8)])
    path(ax, [(2.35, 3.8), (2.35, 2.55)])
    path(ax, [(5.55, 3.8), (5.55, 2.45)])
    path(ax, [(7.25, 3.8), (7.25, 2.45)])
    FS.save(fig, "fig1_scheme")


if __name__ == "__main__":
    main()

