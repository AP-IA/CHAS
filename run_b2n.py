"""Run base training followed by novel evaluation in a separate directory per mode."""
import argparse
from pathlib import Path
import subprocess
import sys

repo = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", required=True, type=Path)
parser.add_argument("--dataset", default="oxford_pets")
parser.add_argument("--mode", choices=["conditional", "none", "learned", "legacy", "pre_attention"], default="conditional")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
dataset = args.dataset
if dataset not in "oxford_pets oxford_flowers imagenet caltech101 food101 fgvc_aircraft ucf101 dtd eurosat stanford_cars sun397".split():
    parser.error("Unknown base-to-novel dataset")
if not args.dry_run and not args.root.is_dir():
    parser.error("Dataset root does not exist")
cfg = "vit_b16_imagenet" if dataset == "imagenet" else "vit_b16"
out = Path("output_cap_v3") / dataset / args.mode / f"seed{args.seed}"
common = [sys.executable, "train.py", "--root", str(args.root.resolve()), "--seed", str(args.seed),
          "--trainer", "CHAS", "--dataset-config-file", f"configs/datasets/{dataset}.yaml",
          "--config-file", f"configs/trainers/CHAS/{cfg}.yaml"]
if not args.dry_run and (repo/out).exists():
    parser.error(f"{out} already exists. Inspect or archive it before starting a new run.")
for split in ("base", "new"):
    cmd = common + ["--output-dir", str(out/split)]
    if split == "new":
        cmd += ["--model-dir", str(out/"base"), "--eval-only"]
    cmd += ["DATASET.NUM_SHOTS", "16", "DATASET.SUBSAMPLE_CLASSES", split,
            "TASK", "B2N", "TRAINER.CHAS.CAP_MODE", args.mode]
    print(subprocess.list2cmdline(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, cwd=repo, check=True)
