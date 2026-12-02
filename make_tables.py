"""Write the LaTeX tables of the paper (complete tabularx blocks) from data/results.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "article", "tables")
os.makedirs(TAB, exist_ok=True)

NAMES = {"FIXED": "Fixed timer", "PI": "PI switching", "DI": "LOAC-DI", "TR": "LOAC-TR", "TSVD": "LOAC-TSVD",
         "NOF": "LOAC-NOF", "TR-E": "LOAC-TR-E", "NOF-E": "LOAC-NOF-E"}
ORDER = ["FIXED", "PI", "DI", "TR", "TSVD", "NOF", "TR-E", "NOF-E"]
GLAB = {"opt_fresh": "Energy-optimal point, fresh sieve, 500 ppmv",
        "opt_aged": "Energy-optimal point, aged sieve, 620 ppmv",
        "test_fresh": "Identification test point, fresh sieve, 500 ppmv"}


def f(x, d):
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        return s[1:] if float(s) == 0 else "$-$" + s[1:]
    return s


def pm(st, d, dstd=None):
    dstd = d if dstd is None else dstd
    if st["std"] == 0:
        return f(st["mean"], d)
    return f"{f(st['mean'], d)} $\\pm$ {f(st['std'], dstd)}"


def write(name, body):
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8") as fh:
        fh.write(body)


def main():
    with open(os.path.join(HERE, "data", "results.json")) as fh:
        R = json.load(fh)
    # ---------------- gain analysis
    rows = []
    for g in R["gain"]:
        if g["label"] not in GLAB:
            continue
        sv = ", ".join(f(x, 3) if x < 1 else f(x, 2) for x in g["sv"])
        v = ", ".join(f(x, 2) for x in g["v_min"])
        rows.append(f"{GLAB[g['label']]} & ({sv}) & {g['kappa']:.0f} & {g['kappa_M']:.0f} & ({v}) \\\\")
    write("tab_gain", "\\begin{tabularx}{\\fulllength}{Xcccc}\n\\toprule\n"
          "\\textbf{Operating Point} & \\textbf{Singular Values} & $\\bm{\\kappa(\\mathbf{B})}$ & "
          "$\\bm{\\kappa(\\mathbf{M})}$ & \\textbf{Weakest Direction} $\\bm{\\mathbf{v}_4}$ \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabularx}\n")
    # ---------------- main closed-loop table
    S = R["summary"]
    rows = []
    for k in ORDER:
        s = S[k]
        name = NAMES[k]
        cells = [pm(s["offspec"], 1), pm(s["max_ppm"], 2), pm(s["e1"], 3), pm(s["e2"], 2), pm(s["duty"], 3),
                 pm(s["spec_duty"], 2), pm(s["du"], 3)]
        if k == "NOF-E":
            name = "\\textbf{" + name + "}"
        rows.append(name + " & " + " & ".join(cells) + " \\\\")
    write("tab_main", "\\begin{tabularx}{\\fulllength}{lCCCCCCC}\n\\toprule\n"
          "\\textbf{Controller} & \\textbf{Off-Spec Cycles per Run} & \\textbf{Max. Product Water (ppmv)} & "
          "\\textbf{Mean $\\bm{|y_1-y_1^*|}$ (decade)} & \\textbf{Mean $\\bm{|y_2-y_2^*|}$ ($^\\circ$C)} & "
          "\\textbf{Heater Duty (GJ/h)} & \\textbf{Specific Duty (GJ/t H$_2$O)} & "
          "\\textbf{Mean $\\bm{\\|\\Delta\\bar u\\|_2}$} \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabularx}\n")
    # ---------------- cost table
    c = R["cost"]
    rows = []
    for r in ["1", "2", "3", "4"]:
        rows.append(f"Pivoted LDL$^{{\\mathsf T}}$ and skeleton pseudo-inverse, $r = {r}$ & {c[r]['flops_ldl']} & "
                    f"{c[r]['flops_law']} & {c[r]['flops_total']} & no \\\\")
    rows.append(f"Symmetric eigendecomposition with eigenvectors (TSVD) & -- & $\\approx${c['svd_flops_estimate']} "
                f"& -- & yes \\\\")
    write("tab_cost", "\\begin{tabularx}{\\textwidth}{Xcccc}\n\\toprule\n"
          "\\textbf{Computation ($\\bm{n = 4}$)} & \\textbf{Factorization} & \\textbf{Control Law} & "
          "\\textbf{With Null-Space Step} & \\textbf{Iterative} \\\\\n\\midrule\n" + "\n".join(rows)
          + "\n\\bottomrule\n\\end{tabularx}\n")
    # ---------------- stress tests
    S30 = R["stress30"]
    BT = R["stress30_breakthrough_runs"]
    T30 = R["stress30_tests"]["offspec"]
    ST = R["stress"]
    rows = []
    for k in ["DI", "TR", "TSVD", "NOF", "TR-E", "NOF-E"]:
        a, b = S30[k], ST["nodither"][k]
        name = "\\textbf{" + NAMES[k] + "}" if k == "NOF-E" else NAMES[k]
        p = "--" if k == "NOF-E" else f"{T30[k]['p']:.3f}"
        rows.append(f"{name} & {pm(a['offspec'], 1)} & {p} & {BT[k]}/30 & {pm(a['duty'], 3)} & "
                    f"{pm(b['offspec'], 1)} & {f(b['max_ppm']['max'], 2)} & {pm(b['duty'], 3)} \\\\")
    write("tab_stress", "\\begin{tabularx}{\\fulllength}{lCCCCCCC}\n\\toprule\n"
          " & \\multicolumn{4}{c}{\\textbf{S1: Measurement Noise $\\bm{\\times}$4 (30 Runs)}} & "
          "\\multicolumn{3}{c}{\\textbf{S2: No Closed-Loop Dither (10 Runs)}} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\n"
          "\\textbf{Controller} & \\textbf{Off-Spec Cycles per Run} & \\textbf{$\\bm{p}$ vs. LOAC-NOF-E} & "
          "\\textbf{Runs above 100 ppmv} & \\textbf{Heater Duty (GJ/h)} & \\textbf{Off-Spec Cycles per Run} & "
          "\\textbf{Worst Product Water (ppmv)} & \\textbf{Heater Duty (GJ/h)} \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabularx}\n")
    # ---------------- plant mismatch
    MM = R["mismatch"]
    rows = []
    for k in ORDER:
        name = "\\textbf{" + NAMES[k] + "}" if k == "NOF-E" else NAMES[k]
        cells = []
        for pl in ("UAx0.5", "UAx2", "kyx0.75"):
            s = MM[pl][k]
            cells += [f(s["offspec"]["mean"], 1), f(s["duty"]["mean"], 3)]
        rows.append(name + " & " + " & ".join(cells) + " \\\\")
    write("tab_mismatch", "\\begin{tabularx}{\\fulllength}{lCCCCCC}\n\\toprule\n"
          " & \\multicolumn{2}{c}{\\textbf{$\\bm{UA \\times 0.5}$}} & \\multicolumn{2}{c}{\\textbf{$\\bm{UA \\times 2}$}} & "
          "\\multicolumn{2}{c}{\\textbf{$\\bm{k_y \\times 0.75}$}} \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
          "\\textbf{Controller} & \\textbf{Off-Spec per Run} & \\textbf{Duty (GJ/h)} & \\textbf{Off-Spec per Run} & "
          "\\textbf{Duty (GJ/h)} & \\textbf{Off-Spec per Run} & \\textbf{Duty (GJ/h)} \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabularx}\n")
    print("tables written")


if __name__ == "__main__":
    main()

