# CSC413 vehicle trajectory forecasting

This project forecasts a vehicle's next six seconds of positions from up to two seconds of history in the nuScenes v1.0-mini dataset. It includes a constant-velocity baseline, a GRU, and a temporal Transformer. The shared trainer is available; evaluation work is still in development.

Use Python 3.12. Install dependencies and run the tests with

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.venv\Scripts\python.exe -m pytest -q
```

`data.py` contains the original preprocessing and dataset implementation. Obtain nuScenes from [the dataset website](https://www.nuscenes.org/) and place a locally prepared `splits.pkl` at `data/processed/splits.pkl`. Data files are ignored by Git. The saved arrays are in metres, while `TrajectoryDataset` divides positions by 10 before returning tensors. Its items contain `past` with shape `(5, 2)`, `mask` with shape `(5,)`, and `future` with shape `(12, 2)`.

The models accept batches of normalized past positions with shape `(B, 5, 2)` and a binary validity mask with shape `(B, 5)`. `forward` returns `(B, 12, 2)` in metres. `forward_scaled` returns normalized positions for comparison with `TrajectoryDataset` targets.

```python
from trajectory_forecasting.models import GRUForecaster

model = GRUForecaster()
predictions_m = model(batch["past"], batch["mask"])
predictions_scaled = model.forward_scaled(batch["past"], batch["mask"])
loss = (predictions_scaled - batch["future"]).square().sum(-1).mean()
```

The shared trainer reads these same `past`, `mask`, and `future` keys. It converts the dataset's normalized future positions back to metres for validation ADE and uses normalized displacement error for the loss. It accepts `ade_fn` when the shared evaluator is ready.

The shared `average_displacement_error` and `final_displacement_error` functions accept predictions and targets in metres. Pass `average_displacement_error` as the trainer's `ade_fn` to use the same metric for checkpoint selection and evaluation.

`ConstantVelocity` also requires a `speed_mps` tensor computed from actual annotation timestamps. The saved split artifact does not contain this speed. `speeds_from_helper` can retrieve it from the nuScenes prediction helper using the saved instance and sample identifiers.

Validate a local split artifact with

```powershell
.venv\Scripts\python.exe -m trajectory_forecasting.validation data/processed/splits.pkl
```

Run the seed-0 GRU and Transformer learning-rate comparison on the local train and validation splits with

```powershell
.venv\Scripts\python.exe scripts\run_initial_experiments.py --output-dir results\runs\initial_seed0
```

The script compares `1e-3` and `3e-4`, saves the best and last checkpoints plus training histories, and selects each model's learning rate by validation ADE. It does not score the test split. Choose a new output directory for each rerun; run artifacts are ignored by Git.
