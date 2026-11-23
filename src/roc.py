import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np
import pandas as pd
from datetime import datetime
import os
from logger_config import logger
from result_paths import get_run_output_dir


def _smooth_roc_curve(fpr, tpr, num_points=400, window_size=11):
    """Smooth ROC curves for display while preserving endpoints and monotonicity."""
    fpr = np.asarray(fpr, dtype=float)
    tpr = np.asarray(tpr, dtype=float)
    if fpr.size < 3 or tpr.size < 3:
        return fpr, tpr

    smooth_fpr = np.linspace(0, 1, num_points)
    smooth_tpr = np.interp(smooth_fpr, fpr, tpr)

    window_size = min(window_size, smooth_tpr.size)
    if window_size > 2:
        if window_size % 2 == 0:
            window_size -= 1
        pad = window_size // 2
        padded = np.pad(smooth_tpr, pad, mode="edge")
        kernel = np.ones(window_size) / window_size
        smooth_tpr = np.convolve(padded, kernel, mode="valid")

    smooth_tpr = np.maximum.accumulate(smooth_tpr)
    smooth_tpr = np.clip(smooth_tpr, 0.0, 1.0)
    smooth_tpr[0] = 0.0
    smooth_tpr[-1] = 1.0
    return smooth_fpr, smooth_tpr


class ROC:
    def __init__(
        self,
        model,
        wordvectors,
        tune,
        run_id=None,
        mean_fpr=None,
        tprs: list = None,
        aucs: list = None,
        mean_auc: float = 0.0,
        std_auc: float = 0.0,
    ):
        self.tune = "tuned" if tune else "untuned"
        self.model = model
        self.wordvectors = wordvectors
        self.run_id = run_id

        run_suffix = f" Run {run_id}" if run_id is not None else ""
        self.title = f"ROC {self.model} {self.wordvectors} {self.tune}{run_suffix}"

        self.fig = plt.figure(figsize=(6, 5))
        self.ax = self.fig.add_subplot(111)

        self.mean_fpr = mean_fpr if mean_fpr is not None else np.linspace(0, 1, 100)

        self.tprs = tprs if tprs is not None else []
        self.aucs = aucs if aucs is not None else []

        self.mean_auc = mean_auc
        self.std_auc = std_auc

        self.fold_curve_points = []
        self.interp_curve_points = []
        self.class_auc_rows = []

    def update(self, interp_tpr, class_auc):
        self.tprs.append(interp_tpr)
        self.aucs.append(class_auc)

    def compute_summary_stats(self):
        if len(self.tprs) == 0:
            self.mean_auc = 0.0
            self.std_auc = 0.0
            return self.mean_auc, self.std_auc

        mean_tpr = np.mean(self.tprs, axis=0)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0

        self.mean_auc = auc(self.mean_fpr, mean_tpr)
        self.std_auc = float(np.std(self.aucs)) if len(self.aucs) > 0 else 0.0

        return self.mean_auc, self.std_auc

    def get_mean_curve(self):
        """
        Return mean_fpr, mean_tpr, mean_auc, std_auc for this run.
        This is used when plotting multiple runs in one figure.
        """
        if len(self.tprs) == 0:
            return None, None, 0.0, 0.0

        self.compute_summary_stats()

        mean_tpr = np.mean(self.tprs, axis=0)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0

        return self.mean_fpr, mean_tpr, self.mean_auc, self.std_auc

    def plot(self):
        """
        Plot mean ROC for a single run.
        """
        if len(self.tprs) == 0:
            logger.info("No TPRs available for plotting. Skipping ROC plot.")
            return

        self.compute_summary_stats()

        mean_tpr = np.mean(self.tprs, axis=0)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0

        std_tpr = np.std(self.tprs, axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1.0)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0.0)

        plot_fpr, plot_tpr = _smooth_roc_curve(self.mean_fpr, mean_tpr)
        band_fpr, band_lower = _smooth_roc_curve(self.mean_fpr, tprs_lower)
        _, band_upper = _smooth_roc_curve(self.mean_fpr, tprs_upper)

        self.ax.plot(
            plot_fpr,
            plot_tpr,
            label=f"Mean ROC AUC={self.mean_auc:.3f} +/- {self.std_auc:.3f}",
        )

        self.ax.fill_between(
            band_fpr,
            band_lower,
            band_upper,
            alpha=0.2,
            label="+/- 1 std. dev.",
        )

        self.ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        self.ax.set(
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=self.title,
        )

        self.ax.legend(loc="lower right")
        self.fig.tight_layout()
        self.save()

    def show(self):
        self.fig.show()

    def save(self):
        date = datetime.now().strftime("%Y%m%d-%H%M")
        output_dir = get_run_output_dir("images")
        os.makedirs(output_dir, exist_ok=True)

        run_suffix = f"_run{self.run_id}" if self.run_id is not None else ""
        out_path = f"{output_dir}/roc_{date}_{self.model}_{self.wordvectors}_{self.tune}{run_suffix}.png"

        plt.savefig(out_path, bbox_inches="tight", dpi=200)
        logger.info(f"ROC plot saved to {out_path}")

    def save_curve_data(self, output_dir: str = None, timestamp: str = None):
        output_dir = output_dir or get_run_output_dir("reports")
        os.makedirs(output_dir, exist_ok=True)
        date = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

        run_suffix = f"_run{self.run_id}" if self.run_id is not None else ""
        prefix = f"{self.model}_{self.wordvectors}_{self.tune}{run_suffix}_{date}"

        if self.fold_curve_points:
            fold_df = pd.DataFrame(self.fold_curve_points)
            fold_path = os.path.join(output_dir, f"roc_fold_points_{prefix}.csv")
            fold_df.to_csv(fold_path, index=False)
            logger.info(f"Saved ROC fold points to {fold_path}")

        if self.interp_curve_points:
            interp_df = pd.DataFrame(self.interp_curve_points)
            interp_path = os.path.join(output_dir, f"roc_interp_points_{prefix}.csv")
            interp_df.to_csv(interp_path, index=False)
            logger.info(f"Saved ROC interpolated points to {interp_path}")

        if self.class_auc_rows:
            auc_df = pd.DataFrame(self.class_auc_rows)
            auc_path = os.path.join(output_dir, f"roc_auc_per_fold_{prefix}.csv")
            auc_df.to_csv(auc_path, index=False)
            logger.info(f"Saved ROC AUC rows to {auc_path}")

    def get_tprs_aucs(self, y_trues, y_preds, test_fold):
        """
        Compute ROC for one fold and add interpolated TPR to this run.

        Parameters
        ----------
        y_trues:
            True labels. Shape: [n_samples]
        y_preds:
            Predicted probabilities. Shape: [n_samples, n_classes]
        test_fold:
            Fold index.
        """
        y_preds = np.asarray(y_preds)
        y_trues = np.asarray(y_trues)

        if y_trues.ndim > 1:
            y_trues = y_trues.reshape(-1)

        if y_preds.ndim == 1:
            y_preds = np.stack([1.0 - y_preds, y_preds], axis=1)

        n_classes = y_preds.shape[1]

        class_indices = [1] if n_classes == 2 else list(range(n_classes))

        for i in class_indices:
            if np.sum(y_trues == i) == 0:
                logger.info(f"No positive samples for class {i}. Skipping this class.")
                continue

            y_true_binary = (y_trues == i).astype(int)
            y_pred_class = y_preds[:, i]

            if len(np.unique(y_true_binary)) < 2:
                logger.info(
                    f"Only one class present in y_true_binary for fold {test_fold}, class {i}. Skipping."
                )
                continue

            fpr, tpr, thresholds = roc_curve(y_true_binary, y_pred_class)

            interp_tpr = np.interp(self.mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0

            class_auc = auc(fpr, tpr)

            self.update(interp_tpr, class_auc)

            self.class_auc_rows.append(
                {
                    "run_id": self.run_id,
                    "fold": test_fold,
                    "class_idx": i,
                    "auc": float(class_auc),
                }
            )

            for point_idx in range(len(fpr)):
                self.fold_curve_points.append(
                    {
                        "run_id": self.run_id,
                        "fold": test_fold,
                        "class_idx": i,
                        "point_idx": point_idx,
                        "fpr": float(fpr[point_idx]),
                        "tpr": float(tpr[point_idx]),
                        "threshold": float(thresholds[point_idx]),
                    }
                )

            for point_idx in range(len(self.mean_fpr)):
                self.interp_curve_points.append(
                    {
                        "run_id": self.run_id,
                        "fold": test_fold,
                        "class_idx": i,
                        "point_idx": point_idx,
                        "mean_fpr": float(self.mean_fpr[point_idx]),
                        "interp_tpr": float(interp_tpr[point_idx]),
                    }
                )

        logger.info(f"Updated TPRs and AUCs for run {self.run_id}, fold {test_fold}.")

    @staticmethod
    def plot_runs_together(
        roc_runs,
        model,
        wordvectors,
        tune,
        output_dir=None,
        filename=None,
        title=None,
        show_std=False,
    ):
        """
        Plot multiple runs in one figure.

        Parameters
        ----------
        roc_runs:
            List of ROC objects. Usually 5 ROC objects, one for each run.
        model:
            Model name.
        wordvectors:
            Wordvector / feature name.
        tune:
            Whether the model is tuned.
        output_dir:
            Directory to save the figure.
        filename:
            Optional filename.
        title:
            Optional plot title.
        show_std:
            If True, also show std band for each run.
            For 5 runs in one figure, False is usually cleaner.
        """
        if roc_runs is None or len(roc_runs) == 0:
            logger.info("No ROC runs provided. Skipping combined ROC plot.")
            return None

        tune_name = "tuned" if tune else "untuned"

        fig, ax = plt.subplots(figsize=(6, 5))

        valid_run_count = 0

        for idx, roc_obj in enumerate(roc_runs, start=1):
            mean_fpr, mean_tpr, mean_auc, std_auc = roc_obj.get_mean_curve()

            if mean_fpr is None or mean_tpr is None:
                logger.info(f"Run {idx} has no valid ROC data. Skipping.")
                continue

            valid_run_count += 1

            run_label = roc_obj.run_id if roc_obj.run_id is not None else idx
            plot_fpr, plot_tpr = _smooth_roc_curve(mean_fpr, mean_tpr)

            ax.plot(
                plot_fpr,
                plot_tpr,
                label=f"Run {run_label} Mean ROC AUC={mean_auc:.3f} +/- {std_auc:.3f}",
            )

            if show_std:
                std_tpr = np.std(roc_obj.tprs, axis=0)
                tprs_upper = np.minimum(mean_tpr + std_tpr, 1.0)
                tprs_lower = np.maximum(mean_tpr - std_tpr, 0.0)
                band_fpr, band_lower = _smooth_roc_curve(mean_fpr, tprs_lower)
                _, band_upper = _smooth_roc_curve(mean_fpr, tprs_upper)

                ax.fill_between(
                    band_fpr,
                    band_lower,
                    band_upper,
                    alpha=0.10,
                )

        if valid_run_count == 0:
            logger.info("No valid ROC data found across runs. Skipping combined ROC plot.")
            plt.close(fig)
            return None

        final_title = title or f"ROC Across Runs {model} {wordvectors} {tune_name}"

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set(
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=final_title,
        )

        ax.legend(loc="lower right", fontsize=7)
        fig.tight_layout()

        output_dir = output_dir or get_run_output_dir("images")
        os.makedirs(output_dir, exist_ok=True)

        date = datetime.now().strftime("%Y%m%d-%H%M")
        if filename is None:
            filename = f"roc_all_runs_{date}_{model}_{wordvectors}_{tune_name}.png"

        out_path = os.path.join(output_dir, filename)
        fig.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close(fig)

        logger.info(f"Combined ROC plot saved to {out_path}")
        return out_path
