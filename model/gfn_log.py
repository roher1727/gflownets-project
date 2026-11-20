# the library only logs to wandb, this one keeps the train metrics to save a csv and a plot

import matplotlib.pyplot as plt
import pandas as pd

from gflownet.utils.logger import Logger


class LocalLogger(Logger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = {}

    def log_metrics(self, metrics, step, use_context=True):
        row = self.rows.setdefault(step, {"step": step})
        for key, value in metrics.items():
            if value is not None and getattr(value, "numel", lambda: 1)() == 1:
                row[key] = float(value)

    def log_rewards_and_scores(self, rewards, logrewards, scores, step, prefix, use_context=True):
        metrics = {"logR mean": logrewards.mean()}
        if scores is not None:
            metrics["U mean"] = scores.mean()  # U clipped
        self.log_metrics(metrics, step)

    def save(self):
        df = pd.DataFrame(list(self.rows.values()))
        df.to_csv(self.logdir / "train.csv", index=False)
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        ax[0].plot(df["step"], df["Loss"])
        ax[0].set_yscale("log")
        ax[0].set_title("tb loss")
        ax[1].plot(df["step"], df["logZ"])
        ax[1].set_title("logZ")
        ax[2].plot(df["step"], df["U mean"])
        ax[2].set_title("mean U of the batch")
        for a in ax:
            a.set_xlabel("step")
        fig.tight_layout()
        fig.savefig(self.logdir / "train.png", dpi=120)
        print("saved", self.logdir / "train.png")
