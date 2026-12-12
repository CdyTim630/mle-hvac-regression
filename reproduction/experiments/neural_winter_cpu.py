"""Reproduce the frozen winter stress check on the CPU backend.

MPS repeatedly completed all 28 training epochs then crashed natively before
saving a checkpoint for this split. This wrapper changes only device selection
in this process; both frozen neural source files, the auto-device specification,
and every training hyperparameter remain unchanged. The manifest records CPU.

This backend differs from the successful March, August, and full-test MPS fits.
The saved checkpoint is authoritative; cross-backend bitwise training identity
is not claimed. Run from the repository root:

    .venv/bin/python -u experiments/neural_winter_cpu.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from experiments import neural_frozen
from experiments.winter_indoor_check import main


if __name__ == '__main__':
    # This is the same narrow runtime override used for the recorded CPU fit.
    neural_frozen.device_for = lambda spec: torch.device('cpu')
    sys.argv = ['winter_indoor_check.py', '--mode', 'neural', '--threads', '3']
    print('Runtime fallback: force CPU after repeated MPS native checkpoint crashes; '
          'frozen specification unchanged.', flush=True)
    main()
