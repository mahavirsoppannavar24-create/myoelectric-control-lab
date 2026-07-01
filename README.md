# myoelectric-control-lab

Offline machine-learning benchmark code for studying EMG hand-gesture recognition in the context of myoelectric prosthetic-control research.

This project is not a medical device, not a real-time prosthesis controller, and not evidence that a prosthetic hand would be safe or reliable in clinical use. It is a reproducible offline benchmark.

## Quick start

Run the synthetic demo without downloading GRABMyo. The generated report is a software pipeline check, not a GRABMyo result:

```powershell
$env:PYTHONPATH='src'
py -m myoelectric_control_lab run --config configs/default.json
```

Run tests:

```powershell
$env:PYTHONPATH='src'
py -m unittest discover -s tests -v
```

Inspect a future local GRABMyo directory:

```powershell
$env:PYTHONPATH='src'
py -m myoelectric_control_lab inspect-dataset --data-root data/raw/grabmyo
```

## Data policy

Do not commit raw EMG datasets. The repository ignores `data/raw/`, `data/interim/`, `data/processed/`, and `artifacts/`.

## Current scope

The runnable default uses synthetic EMG to test the benchmark mechanics: windowing, group-aware subject splits, feature extraction, model fitting, calibration, abstention, and paired clean-vs-corrupted test evaluation. It does not validate prosthetic safety or clinical performance.

The real GRABMyo loader is intentionally separated and not implemented yet. A run should not be described as a GRABMyo benchmark until local GRABMyo files are parsed into the project schema and the split/session metadata has been validated.
