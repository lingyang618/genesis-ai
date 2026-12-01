# Execution environment

- Date: 2026-12-01 (Asia/Tokyo).
- Reused existing Python 3.13.3 / PyTorch 2.15.0 virtual environment; no system changes.
- NumPy is absent. PyTorch emits an optional NumPy initialization warning;
  this project uses tensors and Python lists, never Tensor.numpy().
- Sandboxed process: MPS compiled in, unavailable. An explicit MPS allocation
  reported no supported GPU, mentioning sandbox/VM isolation.
- Same interpreter outside sandbox: MPS available; forward/backward returned
  gradients [2, 2, 2, 2]. Cause: execution sandbox GPU visibility, not missing
  hardware or a missing PyTorch MPS build. No system settings were changed.
- CPU forward/backward and model tests pass. Full model MPS smoke, formal training, checkpoint loading and continuation verified.
- Web-access skill's optional check-deps.mjs was absent; public static corpus
  and upstream attribution were retrieved using HTTPS without browser login.

## Recorded workflow timings

- CPU smoke: 30 updates, about 0.45 s (last recorded snapshot).
- MPS smoke: 30 updates, about 6.25 s, including initial setup/compilation.
- Initial review suite: 118.2804 s, superseded after trainer edge-case fixes.
- Authoritative final suite (`runs/final`): 93.0674 s wall time, 9 runs.
- These are workflow timings, not controlled hardware performance benchmarks.
- Final results use only `runs/final`; prior smoke/review output remains locally
  ignored and is not used to select seeds, steps, or a winning checkpoint.

## Reproduction limits

Exact CPU continuation is tested. A real MPS resume from step 1050 to 1200
(seed42/full) produced the same recorded generation samples and a final validation
loss difference of 5.96e-8, but a maximum parameter difference of about 8.78e-4.
MPS execution is therefore not claimed bitwise reproducible, even on this machine.
The full installed package versions are preserved in `requirements-lock.txt`.
A clean reinstall of these wheels passed during release verification. Both the
minimal workflow and the full nine-run experiment passed in an independent
source copy using that venv; see `reproduction.json`.
