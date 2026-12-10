"""Run the whole pipeline in order (phases 5 to 9 and the phase 11 cross-validation). Graph windows are not shown.
Phase 10 (detector/performance.py) and detector/v2_final_test.py use the test set
and are deliberately separate. v2_final_test.py must be run only once."""
import os
import subprocess
import sys

STEPS = ["analysis/signal_statistics.py", "analysis/frequency_analysis.py",
         "analysis/nonlinear_features.py", "analysis/probability_analysis.py",
         "detector/statistical_testing.py", "detector/likelihood_ratio.py",
         "analysis/wavelet_features.py", "detector/v2_experiment.py"]

for step in STEPS:
    print(f"\n########## {step} ##########", flush=True)
    subprocess.run([sys.executable, step], check=True,
                   env={**os.environ, "MPLBACKEND": "Agg"})
