import glob
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

discount_factors = ["0.5", "0.9", "0.99", "0.7", "1"]
seeds = [1, 2, 3, 4, 5]

for discount in discount_factors:
    all_data = []

    for seed in seeds:
        pattern = f"data/cp_ds{discount}_{seed}_CartPole-v0_*"
        folders = glob.glob(pattern)

        if len(folders) == 0:
            print(f"Missing: discount={discount}, seed={seed}")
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

    plt.plot(
        mean.index,
        mean.values,
        label="Mean Eval Average Return",
        linewidth=2
    )

    plt.fill_between(
        mean.index,
        (mean - std).values,
        (mean + std).values,
        alpha=0.2,
        label="±1 Standard Deviation"
    )

    plt.xlabel("Training Iteration")
    plt.ylabel("Evaluation Average Return")
    plt.title(f"CartPole Policy Gradient (Discount Factor = {discount})")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = f"average_return_discount_{discount}.png"
    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Saved: {filename}")
