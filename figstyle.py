"""Shared plotting style: embedded TrueType fonts, colour-blind-safe (Okabe-Ito) palette."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

COL = {"FIXED": "#999999", "PI": "#56B4E9", "DI": "#E69F00", "TR": "#0072B2", "TSVD": "#009E73",
       "NOF": "#CC79A7", "TR-E": "#000000", "NOF-E": "#D55E00"}
LS = {"FIXED": "--", "PI": "-.", "DI": "-", "TR": ":", "TSVD": "-", "NOF": "--", "TR-E": "-.", "NOF-E": "-"}
LABEL = {"FIXED": "Fixed timer", "PI": "PI switching", "DI": "LOAC-DI", "TR": "LOAC-TR", "TSVD": "LOAC-TSVD",
         "NOF": "LOAC-NOF", "TR-E": "LOAC-TR-E", "NOF-E": "LOAC-NOF-E"}

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "lines.linewidth": 1.0, "axes.linewidth": 0.6,
    "savefig.dpi": C.FIG_DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(name="results.json"):
    with open(os.path.join(HERE, "data", name)) as fh:
        return json.load(fh)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
