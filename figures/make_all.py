"""Rebuild every figure into figures/out/. Run: python figures/make_all.py"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if __name__ == "__main__":
    for f in sorted(HERE.glob("fig[0-9][0-9]_*.py")):
        runpy.run_path(str(f), run_name="__main__")
