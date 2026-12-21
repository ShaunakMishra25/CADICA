# Scripts

Exploratory and diagnostic scripts. These are intentionally separate from the reusable
library code in `src/cadica/`.

| Script                       | Purpose                                                        |
| ---------------------------- | -------------------------------------------------------------- |
| `check_dataset.py`           | Validate raw dataset layout and metadata                       |
| `inspect_videos.py`          | Count videos per patient                                       |
| `inspect_frames.py`          | Frame-count distribution per video                             |
| `inspect_images.py`          | Image dimensions and formats                                   |
| `inspect_model.py`           | Architecture and trainable parameter count                     |
| `view_sequence.py`           | Plot consecutive-frame differences                             |
| `make_repeated_splits.py`    | Build alternative stratified patient-level 5-fold partitions   |
| `repeated_cv_analysis.py`    | Aggregate repeated-split CV results; same-patient bootstrap     |
| `operating_points.py`        | Unbiased ROC operating table for `>70%` prediction             |
| `brightness_analysis.py`     | Quantify raw vs scale-invariant exposure confound and control  |
| `preprocessing_probe.py`     | Feature-level effect of histogram-equalization control         |
| `compare_runs.py`            | Paired per-fold comparison between two run tags                |
| `compare_repeated.py`        | Paired comparison between two repeated-partition conditions    |
| `overlap_analysis.py`        | Brightness-overlap stratum AUC across repeated-CV runs         |
| `predict_patient.py`         | Patient-level inference demo from a checkpoint                 |
| `make_report_figures.py`     | Build final-report figures from saved results                  |

Run them after installing the package (`pip install -e ".[dev]"`):

```bash
python scripts/check_dataset.py
python scripts/view_sequence.py --patient p1 --video v1
```

`view_sequence.py` uses a headless-safe Matplotlib backend and writes its figure to
`results/`.
