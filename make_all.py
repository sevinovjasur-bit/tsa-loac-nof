"""Generate all figures from data/*.json and copy them to ./article/figures/; then build the tables."""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "article", "figures")
SCRIPTS = ["fig_scheme.py", "fig_model.py", "fig_svd.py", "fig_closedloop.py", "fig_sweep.py",
           "make_tables.py"]


def main():
    os.makedirs(ART, exist_ok=True)
    for s in SCRIPTS:
        print("running", s)
        subprocess.run([sys.executable, os.path.join(HERE, s)], check=True, cwd=HERE)
    for f in os.listdir(os.path.join(HERE, "figures")):
        if f.endswith(".pdf"):
            shutil.copy2(os.path.join(HERE, "figures", f), os.path.join(ART, f))
    print("figures copied to", os.path.abspath(ART))


if __name__ == "__main__":
    main()
