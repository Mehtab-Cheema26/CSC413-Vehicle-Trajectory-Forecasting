# Six-second vehicle trajectory forecasting

Two cars can approach an intersection at the same speed and heading even if only one will turn. We test how accurately their next six seconds of motion can be predicted from up to two seconds of observed positions. We compare a gated recurrent unit (GRU), a temporal Transformer and a constant-velocity (CV) baseline using nuScenes v1.0-mini, a ten-scene dataset of annotated urban driving in Boston and Singapore. CV had the lowest test error averaged along the path. The Transformer had the lowest mean error at the six-second endpoint.

## Held-out results

Average displacement error (ADE) is the mean Euclidean distance between predicted and annotated positions over forecast windows and time steps. One window contains one vehicle's observed history and future path around a chosen start time. Final displacement error (FDE) averages the distance between predicted and observed endpoints at the chosen horizon. Both are in metres. Lower is better. For the learned models, the table reports the mean and sample standard deviation across three runs on the same 61 test windows from six vehicles in two scenes. Each window receives equal weight. Each run used a different random seed (0, 1 or 2) for the initial weights and training order. CV is deterministic.

| Model | Parameters | 6 s ADE (m) | 6 s FDE (m) |
| --- | ---: | ---: | ---: |
| Constant velocity | 0 | **5.48** | 13.44 |
| GRU | 30,872 | 6.10 ± 0.82 | 13.88 ± 1.22 |
| Temporal Transformer | 72,856 | 5.79 ± 0.22 | **13.21 ± 0.50** |

CV projects the last measured speed along the current heading. This makes CV a useful baseline for steady motion and nearly stationary vehicles. Its mean two-second endpoint error was 2.03 m versus 2.33 m for the Transformer. At six seconds, the Transformer had a 0.23 m mean endpoint advantage, but one of its three seeds had a higher endpoint error than CV. The standard deviations measure how much the seed changes the score on this fixed test set.

**Motion groups.** Of the 61 windows, 14 ended less than 5 m from the origin. Their ADE was 2.34 m for CV and 4.70 m for the Transformer. Among the other 47 windows, we labeled 20 as possible turns because the observed endpoint lay more than 20 degrees to either side of the initial forward direction. The Transformer reduced ADE by about 0.31 m relative to CV in both these 20 windows and the 27 with smaller angles. The larger path error in the 14 low-displacement windows outweighed those gains. The Transformer also overshot in this group. The mean endpoint distance from the start was 4.01 m in the annotations, 4.68 m for CV and 11.73 m for the Transformer. The median six-second displacement was 49.69 m in training and 12.44 m in test. That change in motion scale is one possible reason for the learned models' difficulty with small displacements. The 20 possible-turn windows come from two vehicles. [Endpoint distances by model and seed](results/motion_endpoints.csv)

**History length.** The 47 windows with all five input positions form a separate fixed cohort. With weights frozen, retaining 0.5, 1 or 2 seconds yielded Transformer ADEs of 8.85, 6.76 and 5.59 m. GRU ADEs were 10.35, 7.67 and 5.85 m. CV scored 5.45 m at all three lengths. Even the shortest history retained the two most recent positions used for its cached speed estimate. Full results include prefix ADE and endpoint FDE at 2, 4 and 6 seconds, scene and vehicle-type breakdowns, and every seed. [Summary by subset](results/summary.csv) · [Individual runs](results/per_seed.csv)

## Two actual test windows

![Two held-out trajectories showing observed history, annotated future and all three forecasts](report/figures/test_examples.png)

The examples are the lowest- and highest-ADE cases of the seed-0 Transformer. We chose the learned architecture by mean validation ADE across the three runs at its selected learning rate, and fixed seed 0 for illustration. In the car example the model follows the bend toward negative x but undershoots, scoring 1.39 m ADE and 4.04 m FDE. In the rigid-bus example the actual endpoint is 16.48 m to the positive-x side of the forward axis. The Transformer predicts 3.48 m to the opposite side, scoring 9.97 m ADE and 21.20 m FDE. Each example is one extreme of the seed-0 run. The overall scores above give every test window equal weight, so vehicles with more windows contribute more to the mean. [Example identifiers and scores](results/test_examples.csv)

## Data

The official nuScenes prediction lists identify vehicles and the keyframes at which they should be forecast. A keyframe is a labeled time instant. The annotation tables supply the positions used to build each track across successive keyframes. A vehicle can appear in overlapping windows. We kept whole scenes together and checked for shared scenes, vehicle identifiers and instance/keyframe pairs across splits. Validation uses scenes 0061 and 0757 from mini_train. Test uses the official mini_val scenes, 0103 and 0916. This is a local held-out evaluation. [nuScenes dataset](https://www.nuscenes.org/nuscenes) · [Official prediction tutorial](https://www.nuscenes.org/tutorials/prediction_tutorial.html)

Vehicle-type and full-history counts are numbers of forecast windows. A full history contains five observed positions, including the current one.

| Split | Scenes | Vehicles | Windows | Cars | Rigid buses | Trucks | Full history |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 6 | 60 | 646 | 560 | 75 | 11 | 495 |
| Validation | 2 | 8 | 96 | 50 | 11 | 35 | 75 |
| Test | 2 | 6 | 61 | 43 | 18 | 0 | 47 |

The coordinate frame is centered on the vehicle at the reference keyframe, with its heading along +y. The loader reverses the history from the nuScenes software toolkit (devkit) into chronological order and adds zeros in any missing early slots. At approximately 2 Hz, four past positions plus the current position span two seconds. A mask distinguishes padding from a true position at the origin. Every target contains twelve future positions. Preprocessing stores coordinates in metres without augmentation. The dataset divides both history and future coordinates by 10. For a batch of `B` windows, the models take `past` of shape `(B, 5, 2)` and `mask` of shape `(B, 5)`. CV also takes a speed in metres per second, calculated from the two most recent annotations and their timestamps. Each model returns `(B, 12, 2)` in metres. The trainer restores target metres for validation ADE, and the evaluator does the same for ADE and FDE.

![Forty sampled training trajectories, a magnified view near their starting position, and a histogram of history lengths](report/figures/training_data.png)

The paths show 40 training windows sampled with seed 0. Gray dots show all 646 annotated training endpoints. The middle panel enlarges the boxed area while preserving the same physical scale horizontally and vertically.

## Models and training

![Forward pass from scaled positions and a validity mask through either encoder into a twelve-position forecast](report/figures/architecture.png)

Both learned models project each 2D position to width 64 and add a fixed sinusoidal encoding of its original time slot. The single-layer GRU processes the observed positions in time order and passes its final 64-dimensional hidden state to the output head. Each of the two Transformer encoder layers uses four attention heads, a feed-forward width of 128, post-residual layer normalization and dropout of 0.1. Attention masks exclude missing positions. The output head reads the representation of the current position. Both use a 64 → 64 → 24 head with ReLU and dropout 0.1 before reshaping and restoring metres. Each includes 192 input-projection and 5,720 head parameters. The GRU encoder adds 24,960. Each Transformer block adds 16,640 attention, 16,576 feed-forward and 256 normalization parameters. Time encodings are fixed.

We minimized squared error in scaled coordinates, summing over x and y and averaging over windows and forecast steps. We used AdamW with batch size 32 and weight decay 0.0001. At seed 0, we tried learning rates of 0.001 and 0.0003 for each architecture, with a maximum of 100 epochs and early stopping after ten epochs without a new best validation ADE. In that order, the two rates yielded 5.523 and 5.592 m for the GRU, and 5.247 and 5.200 m for the Transformer. We therefore used 0.001 for the GRU and 0.0003 for the Transformer. Each final seed used its own minimum-validation-ADE checkpoint. Seed 0's winning tuning run doubled as its final run. [Full configuration](configs/core.json) · [Tuning comparisons](results/tuning.csv) · [All epoch histories](results/learning_curves.csv)

![Training and validation ADE by epoch for the seed-0 GRU and Transformer](report/figures/training_curve.png)

Stars mark the best validation checkpoints at epochs 7 and 20 for the GRU and Transformer. Training ADE is measured with dropout during updates. Validation uses fixed end-of-epoch weights.

## Reproduce

Run the commands from the repository root with Python 3.12. The commands use a POSIX shell. On Windows, WSL can run them as written. In PowerShell, create each environment with `py -3.12 -m venv` and use its `Scripts\python.exe` interpreter.

1. Obtain the official mini annotations and four basemap PNGs, and the prediction list from map expansion v1.3. Under `data/raw/` place `v1.0-mini/*.json`, `maps/*.png` and `maps/prediction/prediction_scenes.json`. Sensor files are unnecessary for this experiment. [Mini release](https://www.nuscenes.org/data/v1.0-mini.tgz) · [Map expansion](https://motional-nuscenes.s3.amazonaws.com/public/v1.0/nuScenes-map-expansion-v1.3.zip)

2. Build the splits and speed cache in a separate environment because the devkit requires NumPy 1.x.

   ```sh
   python3.12 -m venv .tools/nuscenes
   .tools/nuscenes/bin/python -m pip install -r requirements-preprocess.txt
   .tools/nuscenes/bin/python scripts/prepare_splits.py data/raw
   .tools/nuscenes/bin/python scripts/verify_raw_splits.py data/raw data/processed/splits.pkl
   ```

3. Train and evaluate the models. The last command reloads the selected checkpoints and writes six CSVs under `results/`. If you already have the team's saved runs, extract them under `results/runs/final/` and skip the training command.

   ```sh
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements-dev.txt -r requirements-plots.txt
   .venv/bin/python -m pip install --no-build-isolation --no-deps -e .
   .venv/bin/python -m trajectory_forecasting.validation data/processed/splits.pkl
   .venv/bin/python -m pytest -q
   .venv/bin/python scripts/train_core.py --output results/runs/final --device cpu --threads 1
   .venv/bin/python scripts/report_results.py --manifest results/runs/final/manifest.json
   ```

4. Regenerate the architecture diagram and training-data figure, then plot the two seed-0 training histories.

   ```sh
   .venv/bin/python report/plot_methods.py data/processed/splits.pkl
   .venv/bin/python scripts/plot_evaluation.py --out-dir report/figures --curves GRU=results/runs/final/gru/lr_0.001/seed_0/history.csv Transformer=results/runs/final/transformer/lr_0.0003/seed_0/history.csv
   ```

<details>
<summary>Reproduce the two test-example overlays</summary>

Use a new output directory for each evaluation. These commands produce per-window forecasts in metres for CV and both seed-0 checkpoints.

```sh
.venv/bin/python -m trajectory_forecasting.evaluation --split test --model cv --speeds data/processed/speeds.json --output .cache/example-plots/CV
.venv/bin/python -m trajectory_forecasting.evaluation --split test --model gru --checkpoint results/runs/final/gru/lr_0.001/seed_0/best.pt --output .cache/example-plots/GRU
.venv/bin/python -m trajectory_forecasting.evaluation --split test --model transformer --checkpoint results/runs/final/transformer/lr_0.0003/seed_0/best.pt --output .cache/example-plots/Transformer
```

The plotter expects a JSON array with two objects. Start with the two rows in `results/test_examples.csv`, in file order, and retain their fields. Match each row by both `instance` and `sample` to its test entry in `data/processed/splits.pkl` and its entry in each model's `examples.jsonl`. Add the following fields to each object.

- Set `past_m` to the observed `past` positions where `mask` is 1, in chronological order, including the current position.
- Set `future_m` to the twelve `future` positions from the split. These and the saved `past` positions are already in metres.
- Set `predictions_m` to an object with keys `CV`, `GRU`, and `Transformer`, each holding that model's `prediction_m` array.

Save the two objects as `.cache/example-plots/inputs.json` and render the figure.

```sh
.venv/bin/python scripts/plot_evaluation.py --examples .cache/example-plots/inputs.json --out-dir report/figures
```

</details>

## Limitations

All test car windows come from scene 0103 and all bus windows from scene 0916. Their error differences mix road conditions, vehicle identity and vehicle type. Six distinct vehicles and no test trucks give little basis for assessing transfer. Both learned models receive only the target vehicle's history and produce one path. At an intersection, lane geometry and nearby vehicles could help distinguish a turn from a straight route. Predicting several plausible paths could represent the uncertainty that remains.

## Ethical considerations

A planner relying on a single forecast could enter a lane that a bus is turning into. An error directed into the planner's lane may be more consequential than the same distance along the road. More independent scenes, uncertainty-aware forecasts and planning-level checks would be needed to evaluate that use.

## Authors and contributions

Raima Ghosh prepared the vehicle-relative trajectories, observation masks, scene splits and speed cache. Mehtab Cheema implemented the CV, GRU and Transformer models, the original ADE and FDE metrics and their tests, and the core training and tuning runner. He also drafted the README for the final project. Joshua Ramnauth built the shared trainer and checkpointing utilities, tested training reproducibility, and contributed the plotting tools and final figures. Saadullah Shahzad exposed the per-step displacement metric, implemented the evaluator and ablations, and wrote the results and discussion. He ran the final multi-seed experiments for the report, verified the six result tables against the saved checkpoints and training logs, and revised the final README.
