# Six-second vehicle trajectory forecasting

Two cars can approach an intersection at the same speed and heading even if only one will turn. We test how accurately their next six seconds of motion can be predicted from up to two seconds of observed positions. We compare a gated recurrent unit (GRU), a temporal Transformer and a constant-velocity (CV) baseline using nuScenes v1.0-mini, a ten-scene dataset of annotated urban driving in Boston and Singapore. CV had the lowest test error averaged along the path. The Transformer had the lowest mean error at the six-second endpoint.

## Held-out results

Average displacement error (ADE) is the mean Euclidean distance between predicted and annotated positions over forecast windows and time steps. One window contains one vehicle's observed history and future path around a chosen start time. Final displacement error (FDE) averages the distance between predicted and observed endpoints at the chosen horizon. Both are in metres. Lower is better. The learned scores are means and sample standard deviations from three runs on the same 61 test windows. Each run used a different random seed (0, 1 or 2) for the initial weights and training order. CV is deterministic.

| Model | Parameters | 6 s ADE (m) | 6 s FDE (m) |
| --- | ---: | ---: | ---: |
| Constant velocity | 0 | **5.48** | 13.44 |
| GRU | 30,872 | 6.10 ± 0.82 | 13.88 ± 1.22 |
| Temporal Transformer | 72,856 | 5.79 ± 0.22 | **13.21 ± 0.50** |

CV projects the last measured speed along the current heading. This makes CV a useful baseline for steady motion and nearly stationary vehicles. Its mean two-second endpoint error was 2.03 m versus 2.33 m for the Transformer. At six seconds, the Transformer had a 0.23 m mean endpoint advantage, but one of its three seeds had a higher endpoint error than CV. The seed variation describes training reproducibility on these scenes.

**Motion groups.** Of the 61 windows, 14 ended less than 5 m from the origin. Their ADE was 2.34 m for CV and 4.70 m for the Transformer. Among the other 47 windows, we labeled 20 as possible turns because the observed endpoint lay more than 20 degrees from the initial forward direction. The Transformer reduced ADE by about 0.31 m relative to CV in both these 20 windows and the 27 with smaller angles. The larger path error in the 14 low-displacement windows outweighed those gains. The Transformer also overshot in this group. The mean endpoint distance from the start was 4.01 m in the annotations, 4.68 m for CV and 11.73 m for the Transformer. The median six-second displacement was 49.69 m in training and 12.44 m in test. That change in motion scale is one possible reason for the learned models' difficulty with small displacements. The 20 turning windows come from two distinct vehicles. [Endpoint distances by model and seed](results/motion_endpoints.csv)

**History length.** The 47 windows with all five input positions form a separate fixed cohort. With weights frozen, retaining 0.5, 1 or 2 seconds yielded Transformer ADEs of 8.85, 6.76 and 5.59 m. GRU ADEs were 10.35, 7.67 and 5.85 m. CV scored 5.45 m at all three lengths because the two positions used to calculate speed remain available. Full results include prefix ADE and endpoint FDE at 2, 4 and 6 seconds, scene and vehicle-type breakdowns, and every seed. [Summary by subset](results/summary.csv) · [Individual runs](results/per_seed.csv)

## Two actual test windows

![Two held-out trajectories showing observed history, annotated future and all three forecasts](report/figures/test_examples.png)

The examples are the lowest- and highest-ADE cases of the seed-0 Transformer. We chose the learned architecture by mean validation ADE across the three runs at its selected learning rate, and fixed seed 0 for illustration. In the car example the model follows the bend toward negative x but undershoots, scoring 1.39 m ADE and 4.04 m FDE. In the rigid-bus example the actual endpoint is 16.48 m to the positive-x side of the forward axis. The Transformer predicts 3.48 m to the opposite side, scoring 9.97 m ADE and 21.20 m FDE. The extremes illustrate specific behavior. The overall table gives its frequency-weighted performance. [Example identifiers and scores](results/test_examples.csv)

## Data

The official nuScenes prediction lists identify vehicles and the keyframes at which they should be forecast. A keyframe is a labeled time instant. The annotation tables supply the positions used to build each track across successive keyframes. A vehicle can appear in overlapping windows. We kept whole scenes together and checked for shared scenes, vehicle identifiers and instance/keyframe pairs across splits. Validation uses scenes 0061 and 0757 from mini_train. Test uses the official mini_val scenes, 0103 and 0916. This is a local held-out evaluation. [nuScenes dataset](https://www.nuscenes.org/nuscenes) · [Official prediction tutorial](https://www.nuscenes.org/tutorials/prediction_tutorial.html)

| Split | Scenes | Vehicles | Windows | Cars | Rigid buses | Trucks | Full history |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 6 | 60 | 646 | 560 | 75 | 11 | 495 |
| Validation | 2 | 8 | 96 | 50 | 11 | 35 | 75 |
| Test | 2 | 6 | 61 | 43 | 18 | 0 | 47 |

The coordinate frame is centered on the vehicle at the reference keyframe, with its heading along +y. The loader reverses the history from the nuScenes software toolkit (devkit) into chronological order and adds zeros in any missing early slots. At approximately 2 Hz, four past positions plus the current position span two seconds. A mask distinguishes padding from a true position at the origin. Every target contains twelve future positions. There is no augmentation. The dataset divides history and future coordinates by 10. Model inputs have shapes `(B,5,2)` and `(B,5)`. The model returns `(B,12,2)` in metres. For ADE and FDE, the trainer and evaluator multiply the dataset target by 10 exactly once. CV uses a timestamp-derived speed from the previous and reference annotations.

![Forty sampled training trajectories, a magnified view near their starting position, and a histogram of history lengths](report/figures/training_data.png)

The paths show 40 training windows sampled with seed 0. Gray dots show all 646 annotated training endpoints. The middle panel enlarges the boxed area while preserving the same physical scale horizontally and vertically.

## Models and training

![Forward pass from scaled positions and a validity mask through either encoder into a twelve-position forecast](report/figures/architecture.png)

Both learned models project each 2D position to width 64 and add a fixed sinusoidal encoding of its original time slot. The GRU packs valid positions and uses the last hidden state. The Transformer has two encoder layers with four heads, feed-forward width 128, post-residual layer normalization and dropout 0.1. It masks padded keys and reads the current slot. Both use a 64 → 64 → 24 head with ReLU and dropout 0.1 before reshaping and restoring metres. Each includes 192 input-projection and 5,720 head parameters. The GRU encoder adds 24,960. Each Transformer block adds 16,640 attention, 16,576 feed-forward and 256 normalization parameters. Time encodings are fixed.

We minimized the mean summed xy squared error in scaled coordinates with AdamW, batch size 32 and weight decay 0.0001. Each seed-0 architecture tried two learning rates at equal budget (100 epochs maximum, early stopping after ten epochs without validation ADE improvement). The GRU selected 0.001 (5.523 versus 5.592 m), and the Transformer selected 0.0003 (5.200 versus 5.247 m). Each final seed used its own minimum-validation-ADE checkpoint. Seed 0's winning tuning run doubled as its final run. [Full configuration](configs/core.json) · [Tuning comparisons](results/tuning.csv) · [All epoch histories](results/learning_curves.csv)

![Training and validation ADE by epoch for the seed-0 GRU and Transformer](report/figures/training_curve.png)

Stars mark the best validation checkpoints at epochs 7 and 20 for the GRU and Transformer. Training ADE is measured with dropout during updates. Validation uses fixed end-of-epoch weights.

## Reproduce

Run the commands from the repository root with Python 3.12. The example below uses POSIX paths. On Windows create each environment with `py -3.12 -m venv` and use its `Scripts\python.exe` in place of `bin/python`.

1. Obtain the official mini annotations and four basemap PNGs, and the prediction list from map expansion v1.3. Under `data/raw/` place `v1.0-mini/*.json`, `maps/*.png` and `maps/prediction/prediction_scenes.json`. Sensor files are unnecessary for this experiment. [Mini release](https://www.nuscenes.org/data/v1.0-mini.tgz) · [Map expansion](https://motional-nuscenes.s3.amazonaws.com/public/v1.0/nuScenes-map-expansion-v1.3.zip)

2. Build the splits and speed cache in a separate environment because the devkit requires NumPy 1.x.

   ```sh
   python3.12 -m venv .tools/nuscenes
   .tools/nuscenes/bin/python -m pip install -r requirements-preprocess.txt
   .tools/nuscenes/bin/python scripts/prepare_splits.py data/raw
   .tools/nuscenes/bin/python scripts/verify_raw_splits.py data/raw data/processed/splits.pkl
   ```

3. Train, score and plot with the project's pinned runtime.

   ```sh
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements-dev.txt -r requirements-plots.txt
   .venv/bin/python -m pip install --no-build-isolation --no-deps -e .
   .venv/bin/python -m trajectory_forecasting.validation data/processed/splits.pkl
   .venv/bin/python -m pytest -q
   .venv/bin/python scripts/train_core.py --output results/runs/final --device cpu --threads 1
   .venv/bin/python scripts/report_results.py --manifest results/runs/final/manifest.json
   .venv/bin/python report/plot_methods.py data/processed/splits.pkl
   ```

   For just the seed-0 learning-rate comparison, the original entry point remains `python scripts/run_initial_experiments.py --output-dir results/runs/initial_seed0`. For one evaluation run use `python -m trajectory_forecasting.evaluation --help`. Per-window forecasts can be written to a local output directory. The tracked results contain scores, histories, example identifiers and figures. Raw annotations, processed arrays and weights are excluded from Git.

## Limitations

All test car windows come from scene 0103 and all bus windows from scene 0916. Their error differences mix road conditions, vehicle identity and vehicle type. Six distinct vehicles and no test trucks give little basis for assessing transfer. Both learned models receive only the target vehicle's history and produce one path.

## Ethical considerations

A planner relying on a single forecast could enter a lane that a bus is turning into. An error directed into the planner's lane may be more consequential than the same distance along the road. More independent scenes, uncertainty-aware forecasts and planning-level checks would be needed to evaluate that use.

## Authors and contributions

Raima Ghosh worked on trajectory preprocessing, coordinate conventions, masks and scene splits. Mehtab Cheema developed the CV, GRU and Transformer models and the core training and tuning runner. Joshua Ramnauth developed shared training and checkpoint infrastructure, reproducibility and plotting utilities, and the final figures. Saadullah Shahzad developed the evaluation metrics, ablations and result tables, and ran and checked the final training seeds.
