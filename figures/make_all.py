"""Rebuild every figure that comes from results/ into figures/out/. Run: python figures/make_all.py
Figures 12-13 need public market data and are built by reproduce/stress_test.py."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if __name__ == "__main__":
    for f in sorted(HERE.glob("fig[0-9][0-9]_*.py")):
        if f.name.startswith("fig12_13"):
            continue
        runpy.run_path(str(f), run_name="__main__")
