"""Regenerate BENCH-MPS v1 exactly as published (delegates to the experiment builder)."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.argv = [str(ROOT / "experiments" / "bench_mps" / "build_bench_mps.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
