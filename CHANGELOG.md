# Changelog

All notable changes to the FORMIC benchmark are documented here.

## v1.0.2 (2026-11-28)

### Changed

- Packaging only. The dataset archive on Zenodo is now one zip file
  (`formic_ant_swarm_dataset_v1.0.2.zip`) instead of 43 split parts. The data
  files are unchanged: every file in the archive is identical to v1.0.1, and
  only this changelog was updated.

## v1.0.1 (2026-11-27)

### Fixed

- `src/mechanism_ablation.py`: worker processes in the process pool kept the
  parameter overrides of the previous task, because the overrides were applied
  with `setattr` and never reset. With 36 workers and 48 tasks, the last 12
  tasks, which are every `s_shape_maze` run, started with stale settings. Each
  task now restores the default parameters before applying its own overrides.

### Changed

- `analysis/mechanism_ablation.csv` in the dataset record was regenerated with
  the fixed script, with all 48 tasks rerun in one environment. Only the
  `s_shape_maze` rows change substantially. The other scenarios differ from the
  previous file only by run-to-run drift.

The pheromone ablation in `replicates_parallel.py` sets its parameter explicitly
in every task and was not affected.

Mean carrying fraction (%) and deliveries over three seeds, as regenerated:

| Scenario | Full | No exploration | No soft separation | Neither |
|---|---|---|---|---|
| wall_with_door | 51 / 768 | 39 / 682 | 55 / 774 | 39 / 673 |
| narrow_corridor | 47 / 490 | 35 / 368 | 46 / 393 | 21 / 242 |
| central_vertical_wall | 33 / 643 | 32 / 548 | 32 / 598 | 25 / 438 |
| s_shape_maze | 35 / 278 | 27 / 199 | 32 / 210 | 21 / 125 |
