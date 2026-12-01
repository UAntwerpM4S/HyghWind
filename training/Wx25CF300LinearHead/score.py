#!/usr/bin/env python3
"""ABLATION (temporary): Table 2's power scores with the linear-head run added, written only into this folder.

    python training/Wx25CF300LinearHead/score.py

Runs verification/power.py unchanged, with two settings redirected:
  DIRECT  HyghWind plus "HyghWind linear head" (this run's test forecasts, inference/Wx25CF300LinearHead/)
  HERE    this folder, so power.py's figures and data/ CSVs land here and the paper's in verification/
          are not overwritten
All methods are scored on one paired sample, so the linear head only counts inits it has forecast:
run it after the test inference is complete.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "verification"))
import power  # noqa: E402

power.DIRECT = {**power.DIRECT, "HyghWind linear head": "Wx25CF300LinearHead"}
power.HERE = HERE

if __name__ == "__main__":
    power.main()
