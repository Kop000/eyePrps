from datetime import datetime
import os
import textwrap
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from matplotlib.ticker import PercentFormatter

from logger_config import logger
from result_paths import get_run_output_dir


class SHAPAnalyzer:
    """Compute SHAP values and generate analysis/plots for model features."""

    def __init__(self, model: nn.Module, feature_names: List[str]):
        self.model = model
        self.feature_names = list(feature_names) if isinstance(feature_names, (list, tuple)) else []
        self.shap_results: List[Dict[str, Any]] = []
        self.explainer = None

    def analyze_shap(self, test_dataset, device: str = "cpu", max_samples: int = 256) -> Dict[str, Any]:
        logger.info("Running SHAP analysis...")
        self.model.to(device)
        self.model.eval()
        max_samples = int(os.getenv("SHAP_MAX_SAMPLES", str(max_samples)))

        x_flat = []
        sample_metadata = []
        time_steps = None
        features_per_step = None
        metadata_batches = self._build_sample_metadata_batches(test_dataset)

        loader = torch.utils.data.DataLoader(test_dataset)
        with torch.no_grad():
            for batch_idx, (X, _, subj) in enumerate(loader):
                X = X.to(device)
                if X.dim() == 4:
                    # (batch, sentences, time_steps, features) -> sentence-level samples
                    b, s, t, f = X.shape
                    samples = X.view(b * s, t, f)
                    valid_mask = samples.abs().sum(dim=(1, 2)) > 0
                    samples = samples[valid_mask]
                    flat = samples.view(-1, t * f)
                    time_steps, features_per_step = t, f
                    batch_metadata = metadata_batches[batch_idx] if batch_idx < len(metadata_batches) else []
                    valid_count = int(valid_mask.sum().item())
                    sample_metadata.extend(batch_metadata[:valid_count])
                elif X.dim() == 3:
                    # (batch, time_steps, features)
                    b, t, f = X.shape
                    valid = X.abs().sum(dim=(1, 2)) > 0
                    flat = X[valid].view(-1, t * f)
                    time_steps, features_per_step = t, f
                    batch_metadata = metadata_batches[batch_idx] if batch_idx < len(metadata_batches) else []
                    if batch_metadata:
                        sample_metadata.extend(batch_metadata[: int(valid.sum().item())])
                    else:
                        sample_metadata.extend(
                            self._build_fallback_metadata(subj, batch_idx, int(valid.sum().item()))
                        )
                elif X.dim() == 2:
                    # (batch, features)
                    b, f = X.shape
                    valid = X.abs().sum(dim=1) > 0
                    flat = X[valid]
                    time_steps, features_per_step = 1, f
                    batch_metadata = metadata_batches[batch_idx] if batch_idx < len(metadata_batches) else []
                    if batch_metadata:
                        sample_metadata.extend(batch_metadata[: int(valid.sum().item())])
                    else:
                        sample_metadata.extend(
                            self._build_fallback_metadata(subj, batch_idx, int(valid.sum().item()))
                        )
                else:
                    logger.warning(f"Unsupported input dim for SHAP: {X.dim()}")
                    continue

                x_flat.extend(flat.detach().cpu().numpy())
                if len(x_flat) >= max_samples:
                    break

        if not x_flat:
            return {"error": "No samples collected for SHAP analysis"}

        X_np = np.asarray(x_flat[:max_samples])
        sample_metadata = sample_metadata[:max_samples]
        n_features = X_np.shape[1]
        shap_feature_names = self._build_feature_names(n_features, time_steps, features_per_step)

        def model_predict(x_2d: np.ndarray) -> np.ndarray:
            x_tensor = torch.tensor(x_2d, dtype=torch.float32, device=device)
            x_tensor = x_tensor.view(-1, time_steps, features_per_step)

            # Use sentence-level prediction path to avoid subject-level aggregation side effects.
            logits = self.model._predict(x_tensor, subj_mean=False)

            output_size = self.model.config.get("output_size", 1) if hasattr(self.model, "config") else 1
            if output_size > 1:
                probs = torch.softmax(logits.detach(), dim=-1).cpu().numpy()
                # For binary classification, explain only the positive class to avoid
                # redundant complementary outputs that make Kernel SHAP more unstable.
                if probs.ndim == 2 and probs.shape[1] == 2:
                    return probs[:, 1]
                return probs
            return torch.sigmoid(logits.detach()).cpu().numpy()

        try:
            max_background = int(os.getenv("SHAP_MAX_BACKGROUND", "16"))
            max_nsamples = int(os.getenv("SHAP_MAX_NSAMPLES", "128"))
            background = X_np[: min(max_background, len(X_np))]
            recommended_nsamples = max(2 * n_features + 1, 128)
            nsamples = min(recommended_nsamples, max_nsamples)
            if nsamples < recommended_nsamples:
                logger.warning(
                    f"Capping SHAP nsamples from {recommended_nsamples} to {nsamples} "
                    "to avoid excessive memory use."
                )
            logger.info(
                f"SHAP configuration: samples={len(X_np)}, background={len(background)}, "
                f"features={n_features}, nsamples={nsamples}, "
                f"recommended_nsamples={recommended_nsamples}"
            )
            self.explainer = shap.KernelExplainer(model_predict, background, silent=True)
            shap_values = self.explainer.shap_values(X_np, nsamples=nsamples, silent=True)

            shap_analysis = self._analyze_shap_values(shap_values, shap_feature_names)
            result = {
                "date": datetime.now().strftime("%Y%m%d-%H:%M"),
                "shap_analysis": shap_analysis,
                "shap_values": shap_values,
                "feature_names": shap_feature_names,
                "sample_metadata": sample_metadata,
            }
            self.shap_results.append(result)

            logger.info("SHAP analysis completed successfully")
            return shap_analysis

        except Exception as e:
            logger.error(f"SHAP analysis failed: {e}")
            return {"error": f"SHAP analysis failed: {str(e)}"}

    def _build_sample_metadata_batches(self, dataset) -> List[List[Dict[str, Any]]]:
        if not hasattr(dataset, "sentences") or not hasattr(dataset, "sentence_metadata"):
            return []

        sentence_meta_rows = []
        for idx, ((_, _, subj), meta) in enumerate(zip(dataset.sentences, dataset.sentence_metadata)):
            row = {
                "subject": self._normalize_subject(subj),
                "text_id": meta.get("text_id"),
                "sentence_id": meta.get("sentence_id"),
                "dataset_sentence_index": idx,
            }
            sentence_meta_rows.append(row)

        if getattr(dataset, "batch_subjects", False):
            grouped: Dict[Any, List[Dict[str, Any]]] = {}
            for row in sentence_meta_rows:
                grouped.setdefault(row["subject"], []).append(row)
            return [grouped.get(self._normalize_subject(subj), []) for subj in getattr(dataset, "_subjects", [])]

        return [[row] for row in sentence_meta_rows]

    def _build_fallback_metadata(self, subj: Any, batch_idx: int, count: int) -> List[Dict[str, Any]]:
        subject_value = self._normalize_subject(subj)
        rows = []
        for sample_offset in range(count):
            rows.append(
                {
                    "subject": subject_value,
                    "text_id": None,
                    "sentence_id": None,
                    "dataset_sentence_index": None,
                    "batch_index": batch_idx,
                    "batch_sample_offset": sample_offset,
                }
            )
        return rows

    def _normalize_subject(self, subj: Any) -> Any:
        if torch.is_tensor(subj):
            subj = subj.detach().cpu().numpy()
        if isinstance(subj, np.ndarray):
            if subj.size == 1:
                return subj.reshape(-1)[0].item()
            return subj.reshape(-1).tolist()
        if isinstance(subj, (np.integer, np.floating)):
            return subj.item()
        return subj

    def _build_feature_names(self, n_features: int, time_steps: int, features_per_step: int) -> List[str]:
        base_names = self.feature_names
        if len(base_names) == n_features:
            return base_names

        if len(base_names) > 0 and n_features % len(base_names) == 0:
            n_steps = n_features // len(base_names)
            names = []
            for t in range(n_steps):
                for b in base_names:
                    names.append(f"t{t+1}_{b}" if n_steps > 1 else b)
            return names[:n_features]

        if time_steps is not None and features_per_step is not None and time_steps * features_per_step == n_features:
            names = []
            for t in range(time_steps):
                for i in range(features_per_step):
                    base = base_names[i] if i < len(base_names) else f"feature_{i}"
                    names.append(f"t{t+1}_{base}" if time_steps > 1 else base)
            return names

        logger.warning(
            f"Cannot align feature names: provided={len(base_names)}, model_input_features={n_features}. "
            "Fallback to feature_i."
        )
        return [f"feature_{i}" for i in range(n_features)]

    def _analyze_shap_values(self, shap_values: Any, feature_names: List[str]) -> Dict[str, Any]:
        if isinstance(shap_values, list):
            shap_array = np.asarray(shap_values[0])
        else:
            shap_array = np.asarray(shap_values)

        if shap_array.ndim != 2:
            raise ValueError(f"Expected 2D SHAP array, got shape {shap_array.shape}")

        mean_abs = np.mean(np.abs(shap_array), axis=0)
        std_abs = np.std(np.abs(shap_array), axis=0)

        feature_importance = {}
        for i, name in enumerate(feature_names):
            feature_importance[name] = {
                "display_name": self._to_readable_name(name),
                "original_name": name,
                "mean_importance": float(mean_abs[i]),
                "std_importance": float(std_abs[i]),
                "rank": 0,
                "all_shap_values": shap_array[:, i].tolist(),
            }

        sorted_features = sorted(
            feature_importance.items(), key=lambda x: x[1]["mean_importance"], reverse=True
        )
        for rank, (name, _) in enumerate(sorted_features, 1):
            feature_importance[name]["rank"] = rank

        analysis = {
            "shap_summary": {
                "mean_abs_shap": float(np.mean(np.abs(shap_array))),
                "std_abs_shap": float(np.std(np.abs(shap_array))),
                "max_abs_shap": float(np.max(np.abs(shap_array))),
                "min_abs_shap": float(np.min(np.abs(shap_array))),
                "total_features": int(shap_array.shape[1]),
                "total_samples": int(shap_array.shape[0]),
            },
            "feature_importance": feature_importance,
            "top_features": [name for name, _ in sorted_features[:10]],
            "feature_type_analysis": self._analyze_by_feature_type(feature_importance),
            "temporal_analysis": self._analyze_temporal_patterns(shap_array, feature_names),
            "global_summary": self._create_global_summary(shap_array, feature_names),
        }

        readable_names = [feature_importance[name]["display_name"] for name in feature_names]
        self._create_shap_visualizations(shap_array, readable_names, analysis)
        return analysis

    def _to_readable_name(self, name: str) -> str:
        if name.startswith("t") and "_" in name:
            step, base = name.split("_", 1)
            return f"{step} | {self._format_base_feature_name(base)}"
        return self._format_base_feature_name(name)

    def _format_base_feature_name(self, name: str) -> str:
        special_cases = {
            "subj": "Subject ID",
            "text_id": "Text ID",
            "sn": "Sentence ID",
            "wn": "Word Position",
            "gender": "Gender",
            "lang1sum": "L1 Score",
        }
        if name in special_cases:
            return special_cases[name]

        level_prefix = ""
        if name.startswith("TRIAL_"):
            level_prefix = "sentence level "
            name = name[len("TRIAL_"):]
        elif name.startswith("IA_"):
            level_prefix = "word levels "
            name = name[len("IA_"):]

        replacements = [
            ("DWELL_TIME", "Duration"),
            ("FIXATION", "Fixation"),
            ("FIRST", "First"),
            ("SECOND", "Second"),
            ("THIRD", "Third"),
            ("REGRESSION", "Regression"),
            ("PATH", "Path"),
            ("RUN_COUNT", "Run Count"),
            ("TIME", "Time"),
            ("COUNT", "Count"),
            ("INDEX", "Index"),
        ]
        for old, new in replacements:
            name = name.replace(old, new)

        cleaned = name.replace("_", " ").strip()
        return f"{level_prefix}{cleaned}".strip()

    def _wrap_label(self, label: str, width: int = 22) -> str:
        return "\n".join(textwrap.wrap(label, width=width)) if len(label) > width else label

    def _create_shap_visualizations(self, shap_array: np.ndarray, display_names: List[str], analysis: Dict[str, Any]):
        mean_abs = np.mean(np.abs(shap_array), axis=0)
        order = np.argsort(mean_abs)[::-1]
        top_n = min(15, len(order))
        top_idx = order[:top_n]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        top_vals = mean_abs[top_idx]
        top_labels = [display_names[i] for i in top_idx]
        ax1.barh(np.arange(top_n), top_vals, color="skyblue", alpha=0.85)
        ax1.set_yticks(np.arange(top_n))
        ax1.set_yticklabels(top_labels)
        ax1.invert_yaxis()
        ax1.set_title("Top Feature Importance (SHAP)")
        ax1.set_xlabel("Mean |SHAP value|")
        ax1.grid(True, alpha=0.3)

        box_n = min(8, len(order))
        box_idx = order[:box_n]
        data = [shap_array[:, i] for i in box_idx]
        labels = [display_names[i] for i in box_idx]
        if box_n > 0:
            ax2.boxplot(data, vert=False, labels=labels, showfliers=False)
            ax2.set_title("Top Feature SHAP Distribution")
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        png_path = os.path.join(get_run_output_dir("shap"), f"shap_analysis_{ts}.png")
        pdf_path = os.path.join(get_run_output_dir("shap"), f"shap_analysis_{ts}.pdf")
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.close()

    def _analyze_by_feature_type(self, feature_importance_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        grouped: Dict[str, List[float]] = {}
        for name, info in feature_importance_dict.items():
            base = name.split("_", 1)[1] if name.startswith("t") and "_" in name else name
            grouped.setdefault(base, []).append(info["mean_importance"])

        result = {}
        for base, vals in grouped.items():
            result[f"feature_type_{base}"] = {
                "mean_importance": float(np.mean(vals)),
                "std_importance": float(np.std(vals)),
                "count": len(vals),
            }
        return result

    def _analyze_temporal_patterns(self, shap_array: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        buckets: Dict[str, List[float]] = {}
        for i, name in enumerate(feature_names):
            if name.startswith("t") and "_" in name:
                t = name.split("_", 1)[0]
                buckets.setdefault(t, []).extend(np.abs(shap_array[:, i]).tolist())

        if not buckets:
            return {}

        steps = sorted(buckets.keys(), key=lambda x: int(x[1:]) if x[1:].isdigit() else x)
        means = [float(np.mean(buckets[s])) for s in steps]
        return {
            "time_step_importance": {
                "time_steps": steps,
                "mean_importances": means,
                "trend": self._calculate_trend(means),
            }
        }

    def _calculate_trend(self, values: List[float]) -> str:
        if len(values) < 2:
            return "insufficient_data"
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        if slope > 0.01:
            return "increasing"
        if slope < -0.01:
            return "decreasing"
        return "stable"

    def _create_global_summary(self, shap_array: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        flat = shap_array.flatten()
        by_feature = {}
        for i, name in enumerate(feature_names):
            vals = shap_array[:, i]
            by_feature[name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "count": int(len(vals)),
                "all_values": vals.tolist(),
            }

        return {
            "all_shap_values": {
                "mean": float(np.mean(flat)),
                "std": float(np.std(flat)),
                "min": float(np.min(flat)),
                "max": float(np.max(flat)),
                "total_count": int(len(flat)),
            },
            "by_feature": by_feature,
        }

    def plot_shap_summary(self, output_path: str = None, max_features: int = 20):
        try:
            if not self.shap_results:
                logger.warning("No SHAP results to plot")
                return

            feature_accumulator: Dict[str, Dict[str, List[float]]] = {}
            type_accumulator: Dict[str, List[float]] = {}
            all_shap_arrays: List[np.ndarray] = []

            for result in self.shap_results:
                shap_analysis = result["shap_analysis"]
                feature_importance = shap_analysis.get("feature_importance", {})
                for name, info in feature_importance.items():
                    entry = feature_accumulator.setdefault(
                        name,
                        {
                            "display_name": info.get("display_name", name),
                            "mean_importance": [],
                            "std_importance": [],
                        },
                    )
                    entry["mean_importance"].append(float(info.get("mean_importance", 0.0)))
                    entry["std_importance"].append(float(info.get("std_importance", 0.0)))

                for name, info in shap_analysis.get("feature_type_analysis", {}).items():
                    type_accumulator.setdefault(name, []).append(float(info.get("mean_importance", 0.0)))

                shap_values = result.get("shap_values")
                shap_arr = np.asarray(shap_values[0] if isinstance(shap_values, list) else shap_values)
                if shap_arr.size > 0:
                    all_shap_arrays.append(shap_arr.reshape(-1))

            feature_importance = {
                name: {
                    "display_name": info["display_name"],
                    "mean_importance": float(np.mean(info["mean_importance"])),
                    "std_importance": float(np.mean(info["std_importance"])),
                }
                for name, info in feature_accumulator.items()
            }
            type_info = {
                name: {"mean_importance": float(np.mean(values))}
                for name, values in type_accumulator.items()
            }
            combined_shap = np.concatenate(all_shap_arrays) if all_shap_arrays else np.array([])

            if output_path is None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                run_dir = os.path.join(get_run_output_dir("shap"), f"run_{ts}")
                os.makedirs(run_dir, exist_ok=True)
                output_path = os.path.join(run_dir, "shap_summary.png")

            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            fig, axes = plt.subplots(2, 2, figsize=(15, 12))

            top_features = sorted(
                feature_importance.items(), key=lambda x: x[1]["mean_importance"], reverse=True
            )[:max_features]
            y_labels = [self._wrap_label(info.get("display_name", name), width=28) for name, info in top_features]
            means = [info["mean_importance"] for _, info in top_features]
            stds = [info["std_importance"] for _, info in top_features]

            axes[0, 0].barh(range(len(y_labels)), means, xerr=stds, alpha=0.75)
            axes[0, 0].set_yticks(range(len(y_labels)))
            axes[0, 0].set_yticklabels(y_labels)
            axes[0, 0].set_title("Top Feature Importance (SHAP)")
            axes[0, 0].set_xlabel("Mean |SHAP value|")

            type_items = sorted(
                type_info.items(),
                key=lambda item: item[1]["mean_importance"],
                reverse=True,
            )
            type_names = [
                self._wrap_label(self._format_base_feature_name(name.replace("feature_type_", "")), width=20)
                for name, _ in type_items
            ]
            type_means = np.array([v["mean_importance"] for _, v in type_items], dtype=float)
            if len(type_means) > 0 and float(type_means.sum()) > 0:
                type_share = type_means / type_means.sum()
                axes[1, 0].barh(type_names, type_share, alpha=0.8, color="steelblue")
                axes[1, 0].invert_yaxis()
                axes[1, 0].xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
                axes[1, 0].set_title("Feature Importance Ratio")
                axes[1, 0].set_xlabel("Percent of all feature importance")
            else:
                axes[1, 0].axis("off")

            axes[0, 1].axis("off")

            if combined_shap.size > 0:
                axes[1, 1].hist(combined_shap, bins=50, alpha=0.7, edgecolor="black")
                axes[1, 1].set_title("SHAP Value Distribution")
                axes[1, 1].set_xlabel("SHAP Value")
                axes[1, 1].set_ylabel("Frequency")
            else:
                axes[1, 1].axis("off")

            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info(f"SHAP summary plot saved to {output_path}")

        except Exception as e:
            logger.warning(f"Failed to plot SHAP summary: {e}")

    def save_analysis_report(self, output_dir: str = None, run: Optional[int] = None) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_suffix = f"_run{run}" if run is not None else ""
        output_dir = output_dir or get_run_output_dir("shap")
        run_dir = os.path.join(output_dir, f"run_{ts}{run_suffix}")
        os.makedirs(run_dir, exist_ok=True)

        if not self.shap_results:
            logger.warning("No SHAP results to save")
            return ""

        feature_file = os.path.join(run_dir, "shap_feature_importance.csv")
        global_file = os.path.join(run_dir, "shap_global_summary.csv")
        all_file = os.path.join(run_dir, "shap_all_values.csv")
        sentence_file = os.path.join(run_dir, "shap_sentence_importance.csv")
        sentence_plot_file = os.path.join(run_dir, "shap_sentence_importance.png")
        stats_file = os.path.join(run_dir, "shap_statistical_summary.txt")

        rows = []
        all_rows = []
        global_rows = []

        for ridx, result in enumerate(self.shap_results):
            analysis = result["shap_analysis"]
            date = result["date"]

            for fname, info in analysis.get("feature_importance", {}).items():
                rows.append(
                    {
                        "feature": fname,
                        "display_name": info.get("display_name", fname),
                        "mean_importance": info["mean_importance"],
                        "std_importance": info["std_importance"],
                        "rank": info["rank"],
                        "date": date,
                    }
                )

            shap_values = result.get("shap_values")
            shap_arr = np.asarray(shap_values[0] if isinstance(shap_values, list) else shap_values)
            names = result.get("feature_names", [])
            sample_metadata = result.get("sample_metadata", [])
            if shap_arr.ndim == 2 and shap_arr.shape[1] == len(names):
                for s in range(shap_arr.shape[0]):
                    metadata = sample_metadata[s] if s < len(sample_metadata) else {}
                    for f, n in enumerate(names):
                        all_rows.append(
                            {
                                "result_index": ridx,
                                "sample_index": s,
                                "subject": metadata.get("subject"),
                                "text_id": metadata.get("text_id"),
                                "sentence_id": metadata.get("sentence_id"),
                                "dataset_sentence_index": metadata.get("dataset_sentence_index"),
                                "feature": n,
                                "shap_value": shap_arr[s, f],
                                "date": date,
                            }
                        )

            g = analysis.get("global_summary", {})
            all_stats = g.get("all_shap_values", {})
            if all_stats:
                global_rows.append(
                    {
                        "result_index": ridx,
                        "summary_type": "global",
                        "metric": "all_shap_values",
                        "mean": all_stats.get("mean"),
                        "std": all_stats.get("std"),
                        "min": all_stats.get("min"),
                        "max": all_stats.get("max"),
                        "count": all_stats.get("total_count"),
                        "date": date,
                    }
                )

        if rows:
            pd.DataFrame(rows).to_csv(feature_file, index=False)
        if all_rows:
            all_df = pd.DataFrame(all_rows)
            all_df.to_csv(all_file, index=False)

            sentence_df = self._build_sentence_importance_summary(all_df)
            if not sentence_df.empty:
                sentence_df.to_csv(sentence_file, index=False)
                self._plot_sentence_importance_summary(sentence_df, sentence_plot_file)
        if global_rows:
            pd.DataFrame(global_rows).to_csv(global_file, index=False)

        with open(stats_file, "w", encoding="utf-8") as f:
            f.write("SHAP Statistical Summary\n")
            f.write("=" * 50 + "\n")
            for result in self.shap_results:
                a = result["shap_analysis"]
                s = a.get("shap_summary", {})
                f.write(f"Analysis Date: {result['date']}\n")
                f.write(f"Mean |SHAP|: {s.get('mean_abs_shap', 0):.4f}\n")
                f.write(f"Std |SHAP|: {s.get('std_abs_shap', 0):.4f}\n")
                f.write(f"Total Features: {s.get('total_features', 0)}\n")
                f.write(f"Total Samples: {s.get('total_samples', 0)}\n")
                f.write("\nTop 10 Features:\n")
                for i, fname in enumerate(a.get("top_features", [])[:10], 1):
                    imp = a["feature_importance"][fname]["mean_importance"]
                    display = a["feature_importance"][fname].get("display_name", fname)
                    f.write(f"{i}. {display}: {imp:.4f}\n")
                f.write("\n" + "=" * 50 + "\n")

        logger.info(f"SHAP analysis report saved to {run_dir}")
        return feature_file

    def _build_sentence_importance_summary(self, all_df: pd.DataFrame) -> pd.DataFrame:
        required_cols = {"result_index", "sample_index", "shap_value"}
        if all_df.empty or not required_cols.issubset(all_df.columns):
            return pd.DataFrame()

        summary_keys = [
            "result_index",
            "sample_index",
            "subject",
            "text_id",
            "sentence_id",
            "dataset_sentence_index",
            "date",
        ]
        available_keys = [col for col in summary_keys if col in all_df.columns]
        grouped = (
            all_df.assign(abs_shap_value=all_df["shap_value"].abs())
            .groupby(available_keys, dropna=False, as_index=False)
            .agg(
                sum_abs_shap=("abs_shap_value", "sum"),
                mean_abs_shap=("abs_shap_value", "mean"),
                sum_shap=("shap_value", "sum"),
                mean_shap=("shap_value", "mean"),
                feature_count=("feature", "count"),
            )
        )

        grouped["importance_rank_abs"] = grouped["sum_abs_shap"].rank(method="dense", ascending=False).astype(int)
        grouped["importance_rank_signed_desc"] = grouped["sum_shap"].rank(method="dense", ascending=False).astype(int)
        grouped = grouped.sort_values(
            ["importance_rank_abs", "result_index", "sample_index"],
            ascending=[True, True, True],
        )
        return grouped

    def _plot_sentence_importance_summary(self, sentence_df: pd.DataFrame, output_path: str, top_n: int = 20):
        if sentence_df.empty:
            return

        plot_df = sentence_df.sort_values("sum_abs_shap", ascending=False).head(top_n).copy()
        if plot_df.empty:
            return

        def build_label(row: pd.Series) -> str:
            parts = []
            if pd.notna(row.get("text_id")):
                parts.append(f"text {row['text_id']}")
            if pd.notna(row.get("sentence_id")):
                parts.append(f"sent {row['sentence_id']}")
            if pd.notna(row.get("subject")):
                parts.append(f"subj {row['subject']}")
            if not parts:
                parts.append(f"sample {row.get('sample_index')}")
            return " | ".join(parts)

        labels = [self._wrap_label(build_label(row), width=28) for _, row in plot_df.iterrows()]
        abs_vals = plot_df["sum_abs_shap"].to_numpy(dtype=float)
        signed_vals = plot_df["sum_shap"].to_numpy(dtype=float)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, max(8, len(plot_df) * 0.45)))

        ax1.barh(np.arange(len(plot_df)), abs_vals, color="steelblue", alpha=0.85)
        ax1.set_yticks(np.arange(len(plot_df)))
        ax1.set_yticklabels(labels)
        ax1.invert_yaxis()
        ax1.set_title("Top Sentences by Total |SHAP|")
        ax1.set_xlabel("sum |SHAP|")
        ax1.grid(True, alpha=0.3)

        colors = ["indianred" if val >= 0 else "seagreen" for val in signed_vals]
        ax2.barh(np.arange(len(plot_df)), signed_vals, color=colors, alpha=0.85)
        ax2.set_yticks(np.arange(len(plot_df)))
        ax2.set_yticklabels(labels)
        ax2.invert_yaxis()
        ax2.axvline(0.0, color="black", linewidth=1)
        ax2.set_title("Top Sentences by Signed SHAP")
        ax2.set_xlabel("sum SHAP")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()


def create_shap_analyzer(model: nn.Module, feature_names: List[str]) -> SHAPAnalyzer:
    """Factory for SHAP analyzer."""
    return SHAPAnalyzer(model, feature_names)
