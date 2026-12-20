import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

learning_rates = ["0.0001", "0.001", "0.005", "0.01", "0.1"]
seeds = [1, 2, 3, 4, 5]

for lr in learning_rates:
    all_data = []

    for seed in seeds:
        pattern = f"data/cp_ls{lr}_{seed}_CartPole-v0_*"
        folders = glob.glob(pattern)

        if len(folders) == 0:
            print(f"Missing: lr={lr}, seed={seed}")
            continue

        log_dir = folders[0]

        ea = EventAccumulator(log_dir)
        ea.Reload()

        events = ea.Scalars("Eval_AverageReturn")

        steps = [e.step for e in events]
        returns = [e.value for e in events]

        series = pd.Series(returns, index=steps, name=f"seed_{seed}")
        all_data.append(series)

    if len(all_data) == 0:
        continue
      
    results = pd.concat(all_data, axis=1, join="inner")

    mean = results.mean(axis=1)
    std = results.std(axis=1)

    plt.figure(figsize=(10, 6))

    plt.plot(mean.index, mean.values,
             label="Mean Eval Average Return", linewidth=2)

    plt.fill_between(
        mean.index,
        (mean - std).values,
        (mean + std).values,
        alpha=0.2,
        label="±1 Standard Deviation"
    )

    plt.xlabel("Training Iteration")
    plt.ylabel("Evaluation Average Return")
    plt.title(f"CartPole Policy Gradient (Learning Rate = {lr})")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = f"average_return_lr_{lr}.png"
    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Saved: {filename}")
