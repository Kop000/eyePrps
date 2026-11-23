import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from sklearn import metrics
import pandas as pd

class PRE:
    def __init__(
        self,
        model: str,
        wordvectors: str,
        tune: bool,
        run: bool,
    ):
        self.tune = 'tuned' if tune else 'untuned'
        self.model = model
        self.wordvectors = wordvectors
        self.title = f"prediction {self.model} {self.wordvectors} {self.tune}"
        self.run = 'smash' if run else 'normal'
        self.y_pred = pd.DataFrame(columns=["y_true", "y_pred", "run", "fold"])
        self.perform_metrics = pd.DataFrame(columns=["run", "metric", "mean", "std"])

    def save(self, filename: str = ""):
        date = datetime.now().strftime("%Y%m%d-%H%M")
        file = f"./data/image/{filename}_prediction_{date}_{self.model}_{self.wordvectors}_{self.tune}_{self.run}.png"
        os.makedirs(os.path.dirname(file), exist_ok=True) 
        plt.savefig(file, bbox_inches="tight", dpi=500)
        plt.close()

    def plot_residuals(self):
        y_true = np.array(self.y_pred["y_true"].values, dtype=float).flatten()
        y_pred = np.array(self.y_pred["y_pred"].values, dtype=float).flatten()
        residuals = y_true - y_pred
        plt.figure(figsize=(8, 8))
        plt.scatter(y_true, residuals, alpha=0.5)
        plt.xlabel("true Values")
        plt.ylabel("Residuals")
        plt.title("Residual Plot")
        self.save("plot_residuals")

    def plot_normalized_curve(self):
        y_true = np.array(self.y_pred["y_true"].values, dtype=float).flatten()
        y_pred = np.array(self.y_pred["y_pred"].values, dtype=float).flatten()
        scaler = MinMaxScaler()
        y_true_norm = scaler.fit_transform(y_true.reshape(-1, 1)).flatten()
        y_pred_norm = scaler.transform(y_pred.reshape(-1, 1)).flatten()
        plt.figure(figsize=(8, 8))
        plt.plot(y_true_norm, label="Normalized Actual", marker="o")
        plt.plot(y_pred_norm, label="Normalized Predicted", marker="x")
        plt.xlabel("Index")
        plt.ylabel("Normalized Value")
        plt.title("Normalized Actual vs Predicted")
        plt.legend()
        self.save("plot_normalized_curve")

    def update_metrics(self, run, metric, mean, std):
        self.perform_metrics = self.perform_metrics.append({
            "run": run,
            "metric": metric,
            "mean": round(mean, 2),
            "std": round(std, 2)
        }, ignore_index=True)

    def plot_metrics(self):
        date = datetime.now().strftime("%Y%m%d-%H%M")
        file = f"./data/txt/metrics_prediction_{date}_{self.model}_{self.wordvectors}_{self.tune}_{self.run}.xlsx"
        self.perform_metrics.to_excel(file, index=False)
        plt.figure(figsize=(10, 6))
        sns.boxplot(
            data=self.perform_metrics,
            x="metric",
            y="mean",
            showmeans=True
        )
        plt.title("Metrics Distribution by Run")
        plt.ylabel("Mean Value")
        plt.xlabel("Metric")
        plt.legend(title="Run")
        plt.tight_layout()
        self.save("metrics_boxplot")

    def update_regression_metrics(self, y_true, y_pred, fold=None, run=None):
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        for yt, yp in zip(y_true, y_pred):
            self.y_pred = self.y_pred.append({
                "y_true": yt,
                "y_pred": yp,
                "run": run,
                "fold": fold
            }, ignore_index=True)

    def plot_all_runs_scatter(self, save_path="all_runs_folds_scatter"):
        date = datetime.now().strftime("%Y%m%d-%H%M")
        file = f"./data/txt/predict_results_prediction_{date}_{self.model}_{self.wordvectors}_{self.tune}_{self.run}.xlsx"
        self.y_pred.to_excel(file, index=False)
        plt.figure(figsize=(7, 7))
        all_run = self.y_pred["run"].values
        all_y_true = self.y_pred["y_true"].values
        all_y_pred = self.y_pred["y_pred"].values
        runs = np.unique(all_run)
        colors = plt.cm.tab10(np.linspace(0, 1, len(runs)))
        for i, r in enumerate(runs):
            idx = all_run == r
            plt.scatter(all_y_true[idx], all_y_pred[idx], alpha=0.5, label=f'Run {r}', color=colors[i], s=20)
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title("Actual & Predicted Scatter (All Runs & Foldsmean)")
        plt.legend()
        plt.tight_layout()
        self.save(save_path)

    def plot(self):
        self.plot_metrics()
        self.plot_all_runs_scatter()
        self.plot_normalized_curve()
        self.plot_residuals()