"""Demo: patient-level obstructive-disease inference from a saved checkpoint.

Example::

    python scripts/predict_patient.py \
      --checkpoint checkpoints/e18_bin_cnn_s137_fold_3_last.pt \
      --patient p10

The script pools frame probabilities within each video and takes the
elementwise maximum across videos (``video_max``), matching the label
definition used in training. It is a demonstration of the inference path,
not a calibrated clinical tool.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from cadica.config import SAMPLED_FRAMES_PATH, SELECTED_ROOT, class_names_for, label_for
from cadica.data.transforms import build_eval_transform
from cadica.evaluation import aggregate_frame_probabilities
from cadica.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--patient", required=True, help="Patient id, e.g. p10")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    task = config.get("task", "binary")
    class_names = class_names_for(task)

    manifest = pd.read_csv(SAMPLED_FRAMES_PATH)
    rows = manifest[manifest["patient_id"] == args.patient]
    if rows.empty:
        raise SystemExit(f"No frames found for patient {args.patient}")

    model = build_model(
        backbone=config.get("backbone", "cnn"),
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = build_eval_transform(
        intensity_norm=config.get("intensity_norm", "standardize")
    )

    frames_by_video: dict[str, list[np.ndarray]] = {}
    with torch.no_grad():
        for video_id, group in rows.groupby("video_id"):
            for record in group.itertuples(index=False):
                path = Path(record.image_path)
                if not path.is_absolute():
                    path = SELECTED_ROOT / path
                with Image.open(path) as image:
                    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
                probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
                frames_by_video.setdefault(str(video_id), []).append(probs)

    pooled = aggregate_frame_probabilities(frames_by_video, mode="video_max")
    predicted = int(np.argmax(pooled))
    true_label = label_for(str(rows["severity"].iloc[0]), task)

    print("=" * 60)
    print(f"Patient: {args.patient} | videos: {len(frames_by_video)} | "
          f"frames: {len(rows)}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Task: {task} | checkpoint fold: {config.get('fold')} | "
          f"seed: {config.get('seed')}")
    for name, prob in zip(class_names, pooled, strict=True):
        print(f"  p({name:<6}) = {prob:.3f}")
    print(f"Predicted: {class_names[predicted]} | reference label: "
          f"{class_names[true_label]}")
    print("Research demonstration only — not a calibrated clinical decision tool.")


if __name__ == "__main__":
    main()
