"""Generate HW1 2.1 training curves (training steps vs. loss and reward) from local logs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore

RUN_DIR = Path("exp/seed_42_20261223_175628_mse_policy")
WANDB_FILE = next((RUN_DIR / "wandb").glob("run-*.wandb"))
CSV_FILE = RUN_DIR / "log.csv"
OUTPUT_PATH = Path("mse_training_curves.png")


def load_train_loss(wandb_file: Path) -> tuple[np.ndarray, np.ndarray]:
    ds = DataStore()
    ds.open_for_scan(str(wandb_file))
    steps: list[int] = []
    losses: list[float] = []
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") != "history":
            continue
        items = {
            (it.key or "/".join(it.nested_key)): it.value_json
            for it in rec.history.item
        }
        if "train/loss" in items:
            step = int(items.get("_step", rec.history.step.num))
            steps.append(step)
            losses.append(float(items["train/loss"]))
    return np.asarray(steps), np.asarray(losses)


def load_eval_reward(csv_file: Path) -> tuple[np.ndarray, np.ndarray]:
    steps: list[int] = []
    rewards: list[float] = []
    with csv_file.open() as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            rewards.append(float(row["eval/mean_reward"]))
    return np.asarray(steps), np.asarray(rewards)


def main() -> None:
    loss_steps, losses = load_train_loss(WANDB_FILE)
    eval_steps, rewards = load_eval_reward(CSV_FILE)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)

    # Left: Training Loss
    ax = axes[0]
    ax.plot(loss_steps, losses, alpha=0.25, color="#1f77b4", linewidth=1.0, label="Raw train loss")
    window = 15
    if len(losses) >= window:
        kernel = np.ones(window) / window
        smooth = np.convolve(losses, kernel, mode="valid")
        ax.plot(
            loss_steps[window - 1 :],
            smooth,
            color="#1f77b4",
            linewidth=2.0,
            label=f"Moving avg ({window * 100} steps)",
        )
    ax.set_title("MSE Policy: Training Loss", fontsize=12, fontweight="bold")
    ax.set_xlabel("Training Steps")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=False)

    # Right: Evaluation Mean Reward
    ax = axes[1]
    ax.plot(
        eval_steps,
        rewards,
        marker="o",
        color="#2ca02c",
        linewidth=2.2,
        markersize=6,
        label="Eval mean reward (100 eps)",
    )
    ax.axhline(0.5, color="#d62728", linestyle="--", linewidth=1.4, label="Target threshold (0.5)")
    for s, r in zip(eval_steps, rewards, strict=True):
        ax.annotate(
            f"{r:.3f}",
            (s, r),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
        )
    ax.set_title("MSE Policy: Evaluation Mean Reward", fontsize=12, fontweight="bold")
    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Mean Max Reward")
    ax.set_ylim(0.0, 0.78)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=False, loc="lower right")

    fig.suptitle(
        "Push-T Imitation Learning (HW1 2.1 — MSE Policy, MLP 256×3, chunk_size=8)",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, bbox_inches="tight")
    print(f"Saved plot to {OUTPUT_PATH.resolve()}")
    print(f"Train loss points: {len(loss_steps)}, final loss: {losses[-1]:.5f}")
    print(f"Eval points: {len(eval_steps)}, max reward: {rewards.max():.4f} @ step {eval_steps[rewards.argmax()]}")


if __name__ == "__main__":
    main()
