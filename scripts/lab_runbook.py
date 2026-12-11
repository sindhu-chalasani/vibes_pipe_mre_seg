"""
Run the whole evaluation / fine-tuning session in order, stopping at the first failure.

    python scripts/lab_runbook.py \
        --manifest experiments/run1/workspace_root/manifest.json \
        --checkpoint <original checkpoint .pt> \
        --baseline output/infer_realmask

Steps (each writes a log to output/runbook_<name>/):
  1. diversity    Do the MC samples differ? (decides whether "pick the best of 6" can help)
  2. postprocess  Does mask clean-up raise Dice on the baseline outputs?
  3. finetune     Fine-tune the original checkpoint on the train split
  4. infer        Inference with the original AND the fine-tuned model on the same split,
                  same seed and same code, so the comparison is apples to apples
  5. compare      Original vs fine-tuned: Dice, HD95, surface Dice, per scanner

Use --only 1,2 to run just those steps (e.g. while deciding), or --start 4 to resume
after a finished fine-tune. Steps 1, 2 and 5 need no GPU.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
STEPS = {1: "diversity", 2: "postprocess", 3: "finetune", 4: "infer", 5: "compare"}


def banner(n: int, text: str) -> None:
    print(f"\n{'=' * 72}\nStep {n}/5  {text}\n{'=' * 72}", flush=True)


def run(cmd: list[str], log: Path) -> None:
    """Run a command, echoing its output live and saving it to `log`. Exit on failure."""
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
        proc.wait()
    mins = (time.time() - t0) / 60
    if proc.returncode != 0:
        sys.exit(f"\n✗ failed after {mins:.1f} min (exit {proc.returncode}). Full output: {log}")
    print(f"✓ done in {mins:.1f} min. Log: {log}", flush=True)


def step_diversity(baseline: Path, log: Path) -> None:
    metas = [json.loads(p.read_text()) for p in sorted(baseline.glob("*/meta.json"))]
    if not metas:
        sys.exit(f"✗ no */meta.json in {baseline}. Is --baseline an inference output folder?")
    ged = [m["ged"] for m in metas if m.get("ged") is not None]
    div = [m["sample_diversity"] for m in metas if m.get("sample_diversity") is not None]
    spread = [max(m["sample_dice"]) - min(m["sample_dice"]) for m in metas if m.get("sample_dice")]
    best_gain = [max(m["sample_dice"]) - m["dice"] for m in metas if m.get("sample_dice") and m.get("dice") is not None]
    n_samples = metas[0].get("n_mc_samples")

    lines = [f"{len(metas)} subjects, {n_samples} MC samples each"]
    if ged:
        lines.append(f"GED (mean)               {np.mean(ged):.4f}")
    if div:
        lines.append(f"sample diversity (mean)  {np.mean(div):.4f}")
    if spread:
        lines.append(f"Dice spread across samples per subject: mean {np.mean(spread):.4f}, max {np.max(spread):.4f}")
    if best_gain:
        lines.append(f"Best single sample vs mean prediction: {np.mean(best_gain):+.4f} Dice on average")
    if spread:
        if np.mean(spread) < 0.005:
            verdict = ("Samples are nearly identical: choosing the best of them in the GUI will barely change "
                       "the labels. The pseudo-label loop needs a more varied model first.")
        else:
            verdict = ("Samples differ meaningfully: reviewing them in the GUI and exporting the best one is "
                       "worthwhile.")
        lines.append("→ " + verdict)
    text = "\n".join(lines)
    print(text)
    log.write_text(text + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", help="Original checkpoint to fine-tune from (needed for step 3).")
    ap.add_argument("--baseline", default="output/infer_realmask", help="Existing inference output of the original model.")
    ap.add_argument("--name", default="lab_ft1", help="Run name: checkpoints/<name>_*.pt, output/infer_<name>.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], help="Passed to train.py.")
    ap.add_argument("--train-config", default="configs/probabilistic_train.yaml")
    ap.add_argument("--infer-config", default="configs/infer/infer_1.yaml")
    ap.add_argument("--split", help="Split for step 4 (default: the baseline's split, else test).")
    ap.add_argument("--device", help="cuda / cpu for steps 3-4 (default: what the configs say).")
    ap.add_argument("--only", help="Comma-separated step numbers to run, e.g. 1,2")
    ap.add_argument("--start", type=int, default=1, help="First step to run (resume).")
    args = ap.parse_args()

    steps = [int(s) for s in args.only.split(",")] if args.only else [s for s in STEPS if s >= args.start]
    baseline = (REPO / args.baseline) if not Path(args.baseline).is_absolute() else Path(args.baseline)
    new_out = REPO / "output" / f"infer_{args.name}"
    orig_out = REPO / "output" / f"infer_{args.name}_original"
    ckpt_best = REPO / "checkpoints" / f"{args.name}_best.pt"
    logs = REPO / "output" / f"runbook_{args.name}"
    logs.mkdir(parents=True, exist_ok=True)

    # fail fast on missing inputs, before anything long starts
    if not Path(args.manifest).exists():
        sys.exit(f"✗ manifest not found: {args.manifest}")
    if any(s in steps for s in (1, 2)) and not baseline.exists():
        sys.exit(f"✗ baseline output folder not found: {baseline}")
    if 3 in steps and not (args.checkpoint and Path(args.checkpoint).exists()):
        sys.exit("✗ step 3 needs --checkpoint pointing at the original model's .pt file")
    if 4 in steps and 3 not in steps and not ckpt_best.exists():
        sys.exit(f"✗ step 4 needs {ckpt_best}; run step 3 first")
    if 4 in steps and not (args.checkpoint and Path(args.checkpoint).exists()):
        sys.exit("✗ step 4 needs --checkpoint (the original model) to re-run it alongside the fine-tuned one")
    if 5 in steps and 4 not in steps and not (orig_out.exists() and new_out.exists()):
        sys.exit(f"✗ step 5 needs {orig_out} and {new_out}; run step 4 first")

    split = args.split
    if not split and (baseline / "summary.json").exists():
        split = json.loads((baseline / "summary.json").read_text()).get("split")
    split = split or "test"

    print(f"Running steps {steps}. Logs in {logs}")
    for s in steps:
        if s == 1:
            banner(1, "MC sample diversity of the baseline")
            step_diversity(baseline, logs / "1_diversity.txt")
        elif s == 2:
            banner(2, "post-processing on the baseline outputs")
            run([PY, "scripts/eval_postprocess.py", "--output-dir", str(baseline), "--manifest", args.manifest,
                 "--csv", str(logs / "2_postprocess.csv")], logs / "2_postprocess.log")
        elif s == 3:
            banner(3, f"fine-tune {args.checkpoint} for {args.epochs} epochs  (the long one)")
            run([PY, "scripts/train.py", "--config", args.train_config, "--manifest", args.manifest,
                 "--init-checkpoint", args.checkpoint, "--run-name", args.name, "--epochs", str(args.epochs)]
                + (["--lr-schedule", args.lr_schedule] if args.lr_schedule else [])
                + (["--device", args.device] if args.device else []),
                logs / "3_finetune.log")
        elif s == 4:
            banner(4, f"inference on the {split} split: original model, then {ckpt_best.name}")
            for ck, out, tag in ((args.checkpoint, orig_out, "original"), (ckpt_best, new_out, "finetuned")):
                run([PY, "scripts/infer.py", "--config", args.infer_config, "--manifest", args.manifest,
                     "--model-config", args.train_config, "--checkpoint", str(ck),
                     "--save-dir", str(out), "--split", split]
                    + (["--device", args.device] if args.device else []), logs / f"4_infer_{tag}.log")
        elif s == 5:
            banner(5, "compare original (A) vs fine-tuned (B)")
            run([PY, "scripts/compare_runs.py", str(orig_out), str(new_out), "--manifest", args.manifest,
                 "--csv", str(logs / "5_compare.csv")], logs / "5_compare.log")

    print(f"\nAll requested steps finished. Logs and CSVs: {logs}")
    if 5 in steps:
        print(f"To review the fine-tuned predictions in the GUI, set OUTPUT_DIR={new_out} in gui/.env")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
