from typing import TextIO, Tuple, Type, TypeVar, List, Dict, Any, Optional

import csv
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn import metrics

import numpy as np
import shap
import pandas as pd
from Wandb import WandBLogger

from data import EyetrackingDataset, PretrainingDataset

import matplotlib.pyplot as plt
from logger_config import logger
import logging
import constants as const
from lossVisualizer import TrainingVisualizer
from result_paths import build_run_output_path, get_run_output_dir
configs = const.Config()
from baseline_models import BaselineModelFactory
T = TypeVar("T", bound="EyetrackingClassifier")
class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
class EyetrackingClassifier(nn.Module):
    def __init__(self, input_size: int, config):
        super().__init__()
        self.initialize_model(input_size, config)
        self.config = config

    def initialize_model(self, input_size: int, config):
        raise NotImplementedError()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()

    @staticmethod
    def _save_gradient_plots(gradient_log_path: str, gradient_summary_path: str, output_dir: str, fold: int):
        """Save compact gradient diagnostics plots from the per-fold gradient CSV."""
        try:
            grad_df = pd.read_csv(gradient_log_path)
            grad_df = grad_df[pd.to_numeric(grad_df["grad_norm"], errors="coerce").notna()].copy()
            if grad_df.empty:
                logger.warning(f"No valid gradient rows found in {gradient_log_path}; skipping gradient plots")
                return

            grad_df["grad_norm"] = pd.to_numeric(grad_df["grad_norm"], errors="coerce")
            grad_df["grad_mean_abs"] = pd.to_numeric(grad_df["grad_mean_abs"], errors="coerce")
            grad_df["grad_max_abs"] = pd.to_numeric(grad_df["grad_max_abs"], errors="coerce")
            layer_grad_df = grad_df[grad_df["parameter"] != "__total__"].copy()
            if layer_grad_df.empty:
                logger.warning(f"No layer gradient rows found in {gradient_log_path}; skipping gradient plots")
                return

            summary = (
                layer_grad_df.groupby(["fold", "epoch", "batch"], as_index=False)
                .agg(
                    total_grad_norm=("grad_norm", lambda x: float(np.sqrt(np.sum(np.square(x))))),
                    max_layer_grad_norm=("grad_norm", "max"),
                    mean_layer_grad_norm=("grad_norm", "mean"),
                    max_grad_abs=("grad_max_abs", "max"),
                )
            )
            summary.to_csv(gradient_summary_path, index=False)

            plt.figure(figsize=(10, 5))
            plt.plot(summary["epoch"], summary["total_grad_norm"], marker="o", linewidth=1.5)
            plt.yscale("log")
            plt.xlabel("Epoch")
            plt.ylabel("Total gradient norm (log scale)")
            plt.title(f"LSTM gradient flow - fold {fold}")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            total_plot_path = os.path.join(output_dir, f"fold_{fold}_total_gradient_norm.png")
            plt.savefig(total_plot_path, dpi=300, bbox_inches="tight")
            plt.close()

            plt.figure(figsize=(12, 7))
            top_params = (
                layer_grad_df.groupby("parameter")["grad_norm"]
                .max()
                .sort_values(ascending=False)
                .head(12)
                .index
            )
            for parameter in top_params:
                param_df = layer_grad_df[layer_grad_df["parameter"] == parameter].sort_values("epoch")
                plt.plot(param_df["epoch"], param_df["grad_norm"], linewidth=1.2, label=parameter)
            plt.yscale("log")
            plt.xlabel("Epoch")
            plt.ylabel("Layer gradient norm (log scale)")
            plt.title(f"Top parameter gradient norms - fold {fold}")
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=8, loc="best")
            plt.tight_layout()
            layer_plot_path = os.path.join(output_dir, f"fold_{fold}_layer_gradient_norms.png")
            plt.savefig(layer_plot_path, dpi=300, bbox_inches="tight")
            plt.close()

            logger.info(
                f"Saved LSTM gradient diagnostics: {gradient_summary_path}, "
                f"{total_plot_path}, {layer_plot_path}"
            )
        except Exception as e:
            logger.warning(f"Failed to save gradient diagnostic plots for fold {fold}: {e}")

    @staticmethod
    def _is_finite_tensor(tensor: torch.Tensor) -> bool:
        return bool(torch.isfinite(tensor).all().item())

    @staticmethod
    def _log_nonfinite_event(config, message: str):
        logger.warning(message)
        if isinstance(config, dict):
            logger_name = config.get("nonfinite_logger_name", "")
            if logger_name:
                logging.getLogger(logger_name).warning(message)

    def _forward_sentence_batch(self, X: torch.Tensor, pretrain: bool = False) -> torch.Tensor:
        """Return sentence-level logits for a batch of sentence sequences."""
        if X.dim() == 4:
            batch_size, num_sentences, time_steps, features = X.shape
            X_flat = X.view(batch_size * num_sentences, time_steps, features)
            y_pred_flat = self(X_flat, pretrain)
            return y_pred_flat.view(batch_size, num_sentences, -1)
        if X.dim() == 3:
            return self(X, pretrain)
        raise ValueError(f"Unsupported input dimension for sentence forward: {X.dim()}")

    def _get_sentence_level_training_tensors(
        self, X: torch.Tensor, y: torch.Tensor, pretrain: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build sentence-level logits and repeated labels for subject-batched training."""
        if X.dim() != 4:
            y_labels = y.reshape(-1)
            return self(X, pretrain), y_labels.long()

        sentence_logits = self._forward_sentence_batch(X, pretrain)
        sentence_mask = X.abs().sum(dim=(2, 3)) > 0
        subject_labels = y.reshape(-1).long()
        repeated_labels = subject_labels.unsqueeze(1).expand(-1, X.size(1))
        return sentence_logits[sentence_mask], repeated_labels[sentence_mask]

    def _predict(self, X: torch.Tensor, subj_mean: bool = False, pretrain: bool = False) -> torch.Tensor:
        if pretrain:
            y_preds = self(X, pretrain=True)
            return y_preds
        if subj_mean:
            if X.dim() == 4:
                y_pred = self._forward_sentence_batch(X, pretrain)
                logger.debug(f"4D input - X shape: {X.shape}, y_pred shape: {y_pred.shape}")
            elif X.dim() == 3:
                # X = (batch_size, time_steps, features)
                y_pred = self(X, pretrain)
                logger.debug(f"3D input - X shape: {X.shape}, y_pred shape: {y_pred.shape}")
            else:
                raise ValueError(f"Unsupported input dimension: {X.dim()}")

            final_predictions = []
            for batch_X, batch_y_pred in zip(X, y_pred):
                batch_predictions = []
                for sentence_X, sentence_y_pred in zip(batch_X, batch_y_pred):
                    if (
                        sentence_X.count_nonzero() > 0
                    ):  
                        batch_predictions.append(sentence_y_pred)
                if len(batch_predictions) == 0:
                    final_predictions.append(torch.mean(batch_y_pred, dim=0))
                else:
                    final_predictions.append(torch.mean(torch.stack(batch_predictions), dim=0))
            final_y_pred = torch.stack(final_predictions)
            return final_y_pred
        else:
            y_pred = self(X, pretrain)
            return y_pred
    @classmethod
    def pretrain_model(
        cls: Type[T],
        data: PretrainingDataset,
        epochs: int = 50,
        device: str = "cpu",
        config=None,
        patience=7,
        **kwargs,
    ) -> Tuple[T, int]:
        model = cls(data.num_features, config, **kwargs)
        model.to(device)
        model.train()
        weight_decay = config.get("weight_decay", 1e-4 if configs.use_weight_decay else 0.0)
        optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=weight_decay)
        epoch_count = 0
        best_losses = [float("inf")] * patience
        for epoch in range(epochs):
            loader = torch.utils.data.DataLoader(
                data,
                batch_size=config["batch_size"],
                shuffle=True,
                # drop_last=True,
            )
            epoch_count += 1
            epoch_loss = 0
            for X, y, _ in loader:
                X = X.to(device)
                y = y.to(device).float()
                optimizer.zero_grad()
                y_pred = model._predict(X, pretrain=True)
                loss = F.l1_loss(y_pred, y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if all(epoch_loss > i for i in best_losses):
                break
            else:
                best_losses.pop(0)
                best_losses.append(epoch_loss)
        return model

    @classmethod
    def train_model(
        cls: Type[T], 
        data: EyetrackingDataset,
        min_epochs: int = 15,
        max_epochs: int = 100,
        dev_data: EyetrackingDataset = None,
        device: str = "cpu",
        config=None,
        patience=7,
        pretrained_model: T = None,
        visualizer=None,
        fold: int = 0,
        save_training_artifacts: bool = True,
        **kwargs,
    ) -> Tuple[T, int]:
        model = pretrained_model or cls(data.num_features, config, **kwargs)
        model.to(device)
        model.train()
        weight_decay = config.get("weight_decay", 1e-4 if configs.use_weight_decay else 0.0)
        optimizer = optim.Adam(model.parameters(), lr=config["lr"], weight_decay=weight_decay)
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=7, verbose=True, min_lr=1e-6
        )
        epoch_count = 0
        best_losses = [float("inf")] * patience
        max_grad_norm = 5.0  
        earlystop_patience = patience
        best_val_loss = float("inf")
        epochs_no_improve = 0
        best_state = None
        gradient_log_path = None
        gradient_summary_path = None
        gradient_dir = None
        should_log_gradients = hasattr(model, "lstm")
        debug_context = config.get("debug_context", "") if isinstance(config, dict) else ""
        context_prefix = f"[{debug_context}] " if debug_context else ""
        if should_log_gradients:
            gradient_dir = "/data/home/ylin/eyetracking/data/lstm_gradients"
            os.makedirs(gradient_dir, exist_ok=True)
            gradient_log_path = os.path.join(gradient_dir, f"fold_{fold}_gradient_stats.csv")
            gradient_summary_path = os.path.join(gradient_dir, f"fold_{fold}_gradient_summary.csv")
            with open(gradient_log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "fold",
                    "epoch",
                    "batch",
                    "parameter",
                    "grad_norm",
                    "grad_mean_abs",
                    "grad_max_abs",
                    "has_nan",
                    "has_inf",
                ])
            logger.info(f"{context_prefix}LSTM gradient diagnostics will be saved under {gradient_dir}")
        logger.info(f"{context_prefix}Starting training...")
        for epoch in range(max_epochs):
            loader = torch.utils.data.DataLoader(
                data,
                batch_size=config["batch_size"],
                shuffle=configs.shuffle,
            )
            epoch_count += 1
            epoch_loss = 0
            num_batches = 0
            for batch_idx, (X, y, _) in enumerate(loader):
                X = X.to(device)
                
                if configs.mission == "classification":
                    y = y.to(device).long()  # 鍒嗙被浠诲姟闇€瑕?Long 绫诲瀷
                else:
                    y = y.to(device).float()  # 鍥炲綊浠诲姟闇€瑕?Float 绫诲瀷
                
                optimizer.zero_grad()

                if configs.mission == "classification" and data.batch_subjects and X.dim() == 4:
                    sentence_logits, sentence_labels = model._get_sentence_level_training_tensors(X, y)
                    if sentence_logits.size(0) == 0:
                        cls._log_nonfinite_event(
                            config,
                            f"{context_prefix}epoch={epoch} batch={batch_idx} contains no valid sentences after masking; skipping."
                        )
                        continue
                    if not model._is_finite_tensor(sentence_logits):
                        cls._log_nonfinite_event(
                            config,
                            f"{context_prefix}epoch={epoch} batch={batch_idx} produced non-finite sentence logits; "
                            f"logits_shape={tuple(sentence_logits.shape)} labels_shape={tuple(sentence_labels.shape)}; skipping batch."
                        )
                        continue
                    loss = F.cross_entropy(sentence_logits, sentence_labels)
                else:
                    y_pred = model._predict(X, subj_mean=data.batch_subjects)
                    if not model._is_finite_tensor(y_pred):
                        cls._log_nonfinite_event(
                            config,
                            f"{context_prefix}epoch={epoch} batch={batch_idx} produced non-finite predictions; "
                            f"pred_shape={tuple(y_pred.shape)}; skipping batch."
                        )
                        continue
                    if configs.mission == "classification":
                        loss = F.cross_entropy(y_pred, y.reshape(-1))
                    else:
                        loss = F.l1_loss(y_pred, y)
                if not torch.isfinite(loss):
                    cls._log_nonfinite_event(
                        config,
                        f"{context_prefix}epoch={epoch} batch={batch_idx} produced non-finite loss; "
                        f"loss={loss.item() if torch.is_tensor(loss) else loss}; skipping batch."
                    )
                    continue
                loss.backward()
                if should_log_gradients and batch_idx == 0:
                    grad_rows = []
                    total_grad_sq = 0.0
                    for name, param in model.named_parameters():
                        if param.grad is None:
                            grad_rows.append([fold, epoch, batch_idx, name, "", "", "", "", ""])
                            continue

                        grad = param.grad.detach()
                        grad_norm = float(grad.norm(2).item())
                        grad_mean_abs = float(grad.abs().mean().item())
                        grad_max_abs = float(grad.abs().max().item())
                        has_nan = bool(torch.isnan(grad).any().item())
                        has_inf = bool(torch.isinf(grad).any().item())
                        total_grad_sq += grad_norm ** 2
                        grad_rows.append([
                            fold,
                            epoch,
                            batch_idx,
                            name,
                            grad_norm,
                            grad_mean_abs,
                            grad_max_abs,
                            has_nan,
                            has_inf,
                        ])

                    total_grad_norm = total_grad_sq ** 0.5
                    grad_rows.append([
                        fold,
                        epoch,
                        batch_idx,
                        "__total__",
                        total_grad_norm,
                        "",
                        "",
                        "",
                        "",
                    ])
                    with open(gradient_log_path, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerows(grad_rows)
                # 姊害瑁佸壀锛堝湪 backward 鍚庛€乻tep 鍓嶏級
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                optimizer.step()
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else float("inf")

            dev_loss = None
            dev_accuracy = None
            
            if dev_data is not None:
                dev_loss = model.evaluate(dev_data, metric="loss", device=device, silent=True)
                if configs.mission == "classification":
                    dev_accuracy = model.evaluate(dev_data, metric="accuracy", device=device, silent=True)
                model.train()
                if dev_loss is None or not np.isfinite(dev_loss):
                    cls._log_nonfinite_event(
                        config,
                        f"{context_prefix}Epoch {epoch}: Dev loss is non-finite ({dev_loss}); using inf."
                    )
                    dev_loss = float("inf")
                
                if epoch % 5 == 0:
                    logger.info(f"{context_prefix}Epoch {epoch}: Train Loss = {avg_epoch_loss:.4f}, Dev Loss = {dev_loss:.4f}")
                try:
                    scheduler.step(dev_loss)
                except Exception as e:
                    logger.warning(f"Scheduler step failed: {e}")
                # --- /end scheduler step ---

                if dev_loss < best_val_loss - 1e-8:
                    best_val_loss = dev_loss
                    epochs_no_improve = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    epochs_no_improve += 1

                if epoch > min_epochs and all(dev_loss > i for i in best_losses):
                    logger.warning(f"{context_prefix}Early stopping triggered due to no improvement in dev loss.")
                    break
                else:
                    best_losses.pop(0)
                    best_losses.append(dev_loss)
            else:
                if epoch % 5 == 0:
                    logger.info(f"{context_prefix}Epoch {epoch}: Train Loss = {avg_epoch_loss:.4f}")
            
            if visualizer is not None:
                visualizer.add_epoch_data(
                    epoch=epoch,
                    train_loss=avg_epoch_loss,
                    dev_loss=dev_loss,
                    dev_accuracy=dev_accuracy,
                    learning_rate=optimizer.param_groups[0]['lr'],
                    fold=fold
                )
            
            wandb_logger = WandBLogger.get_instance()
            if wandb_logger and wandb_logger.is_enabled():
                metrics_dict = {
                    "epoch": epoch,
                    "train_loss": avg_epoch_loss,
                    "learning_rate": optimizer.param_groups[0]['lr']
                }

                if dev_loss is not None:
                    metrics_dict["dev_loss"] = dev_loss

                if dev_accuracy is not None:
                    metrics_dict["dev_accuracy"] = dev_accuracy

                wandb_logger.log_training_metrics(metrics_dict)

        logger.info(f"{context_prefix}Training completed.")
        if should_log_gradients and gradient_log_path and gradient_summary_path and gradient_dir:
            cls._save_gradient_plots(gradient_log_path, gradient_summary_path, gradient_dir, fold)
        if best_state is not None:
            try:
                model.load_state_dict(best_state)
                logger.info("Loaded best model state from training.")
            except Exception as e:
                logger.warning(f"Failed to load best_state into model: {e}")

        if visualizer is not None and save_training_artifacts:
            try:
                fold_summary_path = visualizer.save_fold_summary_table(fold=fold)
                if fold_summary_path:
                    logger.info(f"Saved fold convergence summary to {fold_summary_path}")
            except Exception as e:
                logger.warning(f"Failed to save fold convergence summary for fold {fold}: {e}")
        return model

    def predict_probs(
        self,
        data: EyetrackingDataset,
        device: str = "cpu",
        per_subj: bool = True,
    ):
        self.to(device)
        self.eval()
        loader = torch.utils.data.DataLoader(data)
        y_preds_class = []
        y_preds = []
        y_trues = []
        subjs = []
        
        logger.info("Starting predict_probs...")
        logger.info(f"Mission: {configs.mission}")
        logger.info(f"Number of batches: {len(loader)}")
        
        for batch_idx, (X, y, subj) in enumerate(loader):
            X = X.to(device)
            y = y.to(device)
            y_pred = self._predict(X, subj_mean=data.batch_subjects)
            if not self._is_finite_tensor(y_pred):
                logger.warning(f"Batch {batch_idx} produced non-finite predictions in predict_probs; skipping batch.")
                continue
            
            logger.debug(f"Batch {batch_idx}: X shape = {X.shape}, y shape = {y.shape}, y_pred shape = {y_pred.shape}")
            logger.debug(f"Batch {batch_idx}: subj = {subj}")
            
            if configs.mission == "classification":
                y_pred_probs = torch.softmax(y_pred, dim=1)
                y_pred_probs = torch.nan_to_num(y_pred_probs, nan=0.5, posinf=1.0, neginf=0.0)
                y_pred_class = torch.argmax(y_pred, dim=1)
                
                # Collect logits/probabilities and labels for this batch.
                y_preds.extend(y_pred_probs.detach().cpu().numpy())
                y_preds_class.extend(y_pred_class.cpu().numpy())  # 淇濆瓨绫诲埆棰勬祴
                y_trues.extend(y.cpu().numpy())
                subjs.extend(subj)
                
                logger.debug(f"Batch {batch_idx}: y_pred_class = {y_pred_class.cpu().numpy()}")
            else:
                # 瀵逛簬鍥炲綊浠诲姟
                y_preds.extend(y_pred.detach().cpu().numpy())
                y_trues.extend(y.cpu().numpy())
                subjs.extend(subj)
        
        logger.debug(f"After processing all batches:")
        logger.debug(f"  y_preds length: {len(y_preds)}")
        logger.debug(f"  y_preds_class length: {len(y_preds_class)}")
        logger.debug(f"  y_trues length: {len(y_trues)}")
        logger.debug(f"  subjs length: {len(subjs)}")

        if configs.mission == "classification" and len(y_preds) == 0:
            logger.warning("predict_probs produced no valid classification predictions; returning empty outputs.")
            return [], [], [], []

        if configs.mission == "classification" and per_subj:
            if not (len(subjs) == len(y_preds_class) == len(y_preds) == len(y_trues)):
                logger.error(
                    "Length mismatch before aggregation: "
                    f"subjs={len(subjs)}, y_preds={len(y_preds)}, "
                    f"y_preds_class={len(y_preds_class)}, y_trues={len(y_trues)}"
                )
                logger.error(f"This indicates a problem in the prediction loop")
                return None, None, None, None
            
            subjs, y_preds, y_preds_class, y_trues = aggregate_per_subject(
                subjs, y_preds, y_preds_class, y_trues
            )
        
        return y_preds, y_trues, y_preds_class, subjs
    def evaluate(
        self,
        data: EyetrackingDataset,
        metric: str = "accuracy",
        per_subj: bool = False,
        device: str = "cpu",
        silent: bool = False,
        capture_hidden_states: bool = False
    ) -> Tuple[float, float, float, float]:
        self.hidden_states = []
        self.to(device)
        self.eval()
        loader = torch.utils.data.DataLoader(data)
        y_preds_class = []
        y_preds = []
        y_trues = []
        subjs = []
        loss = 0
        processed_batches = 0
        
        if capture_hidden_states:
            self.hidden_states = []

        if not silent:
            logger.info("Starting evaluation...")
            logger.info(f"Number of batches in loader: {len(loader)}")
        if len(loader) == 0:
            logger.error("DataLoader is empty. Skipping evaluation.")
            return None
        if configs.mission == "classification":
            for batch_idx, (X, y, subj) in enumerate(loader):
                # 妫€鏌ユ壒娆℃暟鎹?                logger.debug(f"Batch {batch_idx}: X shape = {X.shape}, y shape = {y.shape}")
                
                if X.size(0) == 0 or y.size(0) == 0:
                    logger.warning(f"Batch {batch_idx} has empty tensors. Skipping...")
                    continue
                
                X = X.to(device)
                y = y.to(device).long()
                
                try:
                    if metric == "loss" and data.batch_subjects and X.dim() == 4:
                        sentence_logits, sentence_labels = self._get_sentence_level_training_tensors(X, y)
                        if sentence_logits.size(0) == 0:
                            logger.warning(f"Batch {batch_idx} produced no valid sentence logits. Skipping...")
                            continue
                        if not self._is_finite_tensor(sentence_logits):
                            logger.warning(f"Batch {batch_idx} produced non-finite sentence logits during evaluation. Skipping...")
                            continue
                        batch_loss = F.cross_entropy(sentence_logits, sentence_labels)
                        if not torch.isfinite(batch_loss):
                            logger.warning(f"Batch {batch_idx} produced non-finite sentence loss during evaluation. Skipping...")
                            continue
                        loss += batch_loss.item()
                        processed_batches += 1
                        logger.debug(f"Batch {batch_idx}: processed sentence-level loss successfully")
                        continue

                    y_pred = self._predict(X, subj_mean=data.batch_subjects)
                    if not self._is_finite_tensor(y_pred):
                        logger.warning(f"Batch {batch_idx} produced non-finite predictions during evaluation. Skipping...")
                        continue
                    logger.debug(f"Batch {batch_idx}: y_pred shape = {y_pred.shape}, y shape = {y.shape}")
                    
                    if capture_hidden_states:
                        hidden_state = self.get_hidden_state()
                        if hidden_state is not None:
                            self.hidden_states.append(hidden_state)
                    
                    if y_pred.size(0) == 0:
                        logger.warning(f"Batch {batch_idx} produced empty predictions. Skipping...")
                        continue
                    
                    y_squeezed = y.reshape(-1)
                    logger.debug(f"Batch {batch_idx}: y_squeezed shape = {y_squeezed.shape}")
                    
                    if y_pred.size(0) != y_squeezed.size(0):
                        logger.warning(f"Batch {batch_idx} shape mismatch: y_pred batch_size={y_pred.size(0)}, y batch_size={y_squeezed.size(0)}. Skipping...")
                        continue
                    
                    batch_loss = F.cross_entropy(y_pred, y_squeezed)
                    if not torch.isfinite(batch_loss):
                        logger.warning(f"Batch {batch_idx} produced non-finite batch loss during evaluation. Skipping...")
                        continue
                    loss += batch_loss.item()
                    
                    y_pred_class = torch.argmax(y_pred, dim=1)
                    y_preds.extend(y_pred.detach().cpu().numpy())
                    y_trues.extend(y.cpu().numpy())
                    y_preds_class.extend(y_pred_class.cpu().numpy())
                    subjs.extend(subj)
                    processed_batches += 1
                    
                    logger.debug(f"Batch {batch_idx}: processed successfully")
                    
                except Exception as e:
                    logger.error(f"Error processing batch {batch_idx}: {e}")
                    logger.error(f"X shape: {X.shape}, y shape: {y.shape}")
                    continue

            if processed_batches == 0:
                logger.error("No valid predictions found during evaluation.")
                if metric == "loss":
                    return float("inf")
                if metric == "all":
                    return 0.0, 0.0, 0.0, 0.0
                return 0.0
            
            if not silent:
                logger.info(f"Successfully processed {processed_batches}/{len(loader)} batches")

            if per_subj:
                logger.debug(f"Before aggregation: y_preds_class length = {len(y_preds_class)}, y_trues length = {len(y_trues)}")
                try:
                    subjs, y_preds, y_preds_class, y_trues = aggregate_per_subject(
                        subjs, y_preds, y_preds_class, y_trues
                    )
                except Exception as e:
                    logger.error(f"Error during aggregation: {e}")
                    if metric == "loss":
                        return float("inf")
                    if metric == "all":
                        return 0.0, 0.0, 0.0, 0.0
                    return 0.0

            if metric == "accuracy":
                accuracy = metrics.accuracy_score(y_trues, y_preds_class)
                if not silent:
                    logger.info(f"Accuracy: {accuracy:.4f}")
                return accuracy
            elif metric == "loss":
                avg_loss = loss / processed_batches if processed_batches > 0 else float('inf')
                if not silent:
                    logger.info(f"Avg Loss: {avg_loss:.4f} (total_loss={loss:.4f}, batches={processed_batches})")
                return avg_loss
            elif metric == "f1":
                f1 = metrics.f1_score(y_trues, y_preds_class, average="macro", zero_division=0)
                if not silent:
                    logger.info(f"F1 Score: {f1:.4f}")
                return f1
            elif metric == "all":
                accuracy = metrics.accuracy_score(y_trues, y_preds_class)
                precision = metrics.precision_score(y_trues, y_preds_class, average="macro", zero_division=0)
                recall = metrics.recall_score(y_trues, y_preds_class, average="macro")
                f1 = metrics.f1_score(y_trues, y_preds_class, average="macro", zero_division=0)
                if not silent:
                    logger.info(f"Metrics - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
                return accuracy, precision, recall, f1
            else:
                raise ValueError(f"Unknown metric '{metric}'")
        else:
            for X, y, _ in loader:
                X = X.to(device)
                y = y.to(device).float()
                y_pred = self._predict(X, subj_mean=data.batch_subjects)
                y_preds.extend(y_pred.detach().cpu().numpy())
                y_trues.extend(y.cpu().numpy())
                
            if metric == "mse":
                mse = metrics.mean_squared_error(y_trues, y_preds)
                if not silent:
                    logger.info(f"MSE: {mse:.4f}")
                return mse
            elif metric == "mae":
                mae = metrics.mean_absolute_error(y_trues, y_preds)
                if not silent:
                    logger.info(f"MAE: {mae:.4f}")
                return mae
            elif metric == "r2":
                r2 = metrics.r2_score(y_trues, y_preds)
                if not silent:
                    logger.info(f"R虏: {r2:.4f}")
                return r2
            elif metric == "mape":
                mape = np.mean(np.abs((np.array(y_trues) - np.array(y_preds)) / np.array(y_trues))) * 100
                if not silent:
                    logger.info(f"MAPE: {mape:.4f}%")
                return mape
            elif metric == "median_ae":
                median_ae = metrics.median_absolute_error(y_trues, y_preds)
                if not silent:
                    logger.info(f"Median Absolute Error: {median_ae:.4f}")
                return median_ae
            elif metric == "loss":
                avg_loss = loss / len(loader) if len(loader) > 0 else float('inf')
                if not silent:
                    logger.info(f"Avg Loss: {avg_loss:.4f} (total_loss={loss:.4f}, batches={len(loader)})")
                return avg_loss
            elif metric == "all":
                mse = metrics.mean_squared_error(y_trues, y_preds)
                mae = metrics.mean_absolute_error(y_trues, y_preds)
                r2 = metrics.r2_score(y_trues, y_preds)
                mape = np.mean(np.abs((np.array(y_trues) - np.array(y_preds)) / np.array(y_trues))) * 100
                median_ae = metrics.median_absolute_error(y_trues, y_preds)
                if not silent:
                    logger.info(f"Metrics - MSE: {mse:.4f}, MAE: {mae:.4f}, R虏: {r2:.4f}, MAPE: {mape:.4f}%, Median AE: {median_ae:.4f}")
                return mse, mae, r2, mape, median_ae
            else:
                raise ValueError(f"Unknown metric '{metric}'")
    
class LSTMClassifier(EyetrackingClassifier):
    def initialize_model(self, input_size: int, config):
        self.use_attention = config.get("attention", True) and configs.use_attention
        self.lstm = nn.LSTM(input_size, config["lstm_hidden_size"], batch_first=True, bidirectional=True)
        embed_dim = config["lstm_hidden_size"] * 2 
        if self.use_attention:
            num_heads = config.get("attention_heads", 4)
            attention_dropout = config.get("attention_dropout", 0.1) if configs.use_attention_dropout else 0.0
            self.attention = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                batch_first=True,
                dropout=attention_dropout
            )
        else:
            self.attention = None
        
        self.linear1 = nn.Linear(embed_dim, 15)
        self.classifier_dropout = nn.Dropout(config.get("dropout", 0.0))
        self.linear2 = nn.Linear(15, config["output_size"])
        self.pretrain_output = nn.Linear(15, input_size)
        
        self.attention_weights = None
        self.feature_importance = None
        self.shap_analyzer = None
        self.input_size = input_size
        
        self.lstm_outputs = {}  # 淇濆瓨姣忎釜subject鐨凩STM杈撳嚭
        self.current_subject = None  # 褰撳墠澶勭悊鐨剆ubject
        self.current_text_id = None  # 褰撳墠澶勭悊鐨則ext_id
        self.save_lstm_outputs_flag = False  # 鎺у埗鏄惁淇濆瓨LSTM杈撳嚭鐨勬爣蹇?
    def forward(self, input: torch.Tensor, pretrain: bool = False, subject: int = None, text_id: int = None) -> torch.Tensor:
        input = torch.nan_to_num(input, nan=0.0, posinf=0.0, neginf=0.0)
        input = input.clamp(min=-1e4, max=1e4)
        # mask: True 表示有效 time step，False 表示 padding
        mask = (input.abs().sum(dim=-1) > 0)   # [B, T]
        lengths = mask.sum(dim=1)
        safe_lengths = lengths.clamp(min=1).to(torch.int64).cpu()

        packed_input = pack_padded_sequence(
            input,
            safe_lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, (lstm_hidden, lstm_cell) = self.lstm(packed_input)
        lstm_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=input.size(1),
        )
        lstm_output = torch.nan_to_num(lstm_output, nan=0.0, posinf=0.0, neginf=0.0)
        lstm_output = lstm_output.clamp(min=-1e4, max=1e4)

        valid_sequence_mask = (lengths > 0).to(lstm_hidden.dtype).view(1, -1, 1)
        lstm_hidden = lstm_hidden * valid_sequence_mask
        lstm_hidden = torch.nan_to_num(lstm_hidden, nan=0.0, posinf=0.0, neginf=0.0)
        self.lstm_hidden_state = lstm_hidden.detach().cpu()

        if subject is not None and text_id is not None and self.save_lstm_outputs_flag:
            self.current_subject = subject
            self.current_text_id = text_id
            self.lstm_outputs[f"{subject}_{text_id}"] = lstm_output.detach().cpu()

        if self.use_attention and self.attention is not None:
            # key_padding_mask 里 True 表示要被mask掉的位置
            valid_rows = lengths > 0
            attn_output = torch.zeros_like(lstm_output)
            attn_weights = None
            if valid_rows.any():
                valid_lstm_output = lstm_output[valid_rows]
                valid_key_padding_mask = ~mask[valid_rows]
                valid_attn_output, valid_attn_weights = self.attention(
                    valid_lstm_output,
                    valid_lstm_output,
                    valid_lstm_output,
                    key_padding_mask=valid_key_padding_mask,
                )
                valid_attn_output = torch.nan_to_num(
                    valid_attn_output, nan=0.0, posinf=0.0, neginf=0.0
                )
                valid_attn_weights = torch.nan_to_num(
                    valid_attn_weights, nan=0.0, posinf=0.0, neginf=0.0
                )
                attn_output[valid_rows] = valid_attn_output
                attn_weights = torch.zeros(
                    input.size(0),
                    input.size(1),
                    input.size(1),
                    device=valid_attn_weights.device,
                    dtype=valid_attn_weights.dtype,
                )
                attn_weights[valid_rows] = valid_attn_weights
            self.attention_weights = (
                attn_weights.detach().cpu() if attn_weights is not None else None
            )
            mask_float = mask.unsqueeze(-1).float()   # [B, T, 1]
            attn_output = attn_output * mask_float
            pooled_output = attn_output.sum(dim=1) / mask_float.sum(dim=1).clamp(min=1.0)
        else:
            mask_float = mask.unsqueeze(-1).float()   # [B, T, 1]
            lstm_output = lstm_output * mask_float
            pooled_output = lstm_output.sum(dim=1) / mask_float.sum(dim=1).clamp(min=1.0)
        pooled_output = torch.nan_to_num(pooled_output, nan=0.0, posinf=0.0, neginf=0.0)
        pooled_output = pooled_output.clamp(min=-1e4, max=1e4)

        linear1_output = F.relu(self.linear1(pooled_output))
        linear1_output = torch.nan_to_num(linear1_output, nan=0.0, posinf=0.0, neginf=0.0)
        linear1_output = self.classifier_dropout(linear1_output)

        if pretrain:
            linear_output = linear1_output.squeeze(1)
        else:
            linear_output = self.linear2(linear1_output)  # logits for cross_entropy
        linear_output = torch.nan_to_num(linear_output, nan=0.0, posinf=1e4, neginf=-1e4)
        linear_output = linear_output.clamp(min=-1e4, max=1e4)

        return linear_output
    def get_hidden_state(self) -> Optional[torch.Tensor]:
        if hasattr(self, 'lstm_hidden_state'):
            return self.lstm_hidden_state
        return None
    
    def save_lstm_outputs(self, output_dir: str = None):
        """Save per-subject LSTM outputs as CSV files."""
        if not hasattr(self, "lstm_outputs") or not self.lstm_outputs:
            logger.warning("No LSTM outputs available to save")
            return

        import os
        import pandas as pd

        output_dir = output_dir or get_run_output_dir("hidden_states", "lstm_outputs")
        os.makedirs(output_dir, exist_ok=True)

        for key, lstm_output in self.lstm_outputs.items():
            batch_size, sequence_length, hidden_dim = lstm_output.shape
            lstm_output_2d = lstm_output.reshape(-1, hidden_dim)
            columns = [f"hidden_dim_{i}" for i in range(hidden_dim)]
            df = pd.DataFrame(lstm_output_2d.numpy(), columns=columns)

            sentence_indices = []
            word_indices = []
            for sentence_idx in range(batch_size):
                for word_idx in range(sequence_length):
                    sentence_indices.append(sentence_idx)
                    word_indices.append(word_idx)

            df["sentence_index"] = sentence_indices
            df["word_index"] = word_indices

            filename = os.path.join(output_dir, f"{key}_lstm_output.csv")
            df.to_csv(filename, index=False)
            logger.info(f"LSTM output saved for {key}: {filename}")

    def get_lstm_output(self, subject: int, text_id: int) -> Optional[torch.Tensor]:
        key = f"{subject}_{text_id}"
        if hasattr(self, "lstm_outputs") and key in self.lstm_outputs:
            return self.lstm_outputs[key]
        return None
        if self.shap_analyzer is None:
            from shap_analyzer import create_shap_analyzer
            self.shap_analyzer = create_shap_analyzer(self, feature_names, sti_features)
    
        return self.shap_analyzer.analyze_shap(test_dataset, device)
    def get_attention_analysis(self, feature_names: List[str] = None) -> Dict[str, Any]:
        if self.attention_weights is None:
            return {"error": "No attention weights available. Run prediction first."}
            
        attention_analysis = {
            "attention_weights": self.attention_weights.numpy(),
            "attention_summary": {
                "mean_attention": float(self.attention_weights.mean()),
                "std_attention": float(self.attention_weights.std()),
                "max_attention": float(self.attention_weights.max()),
                "min_attention": float(self.attention_weights.min())
            }
        }
        if feature_names:
            sample_attention = self.attention_weights[0]  
            word_attention = sample_attention.mean(axis=0)
            
            attention_analysis["word_attention"] = {
                feature_names[i]: float(word_attention[i]) 
                for i in range(min(len(feature_names), len(word_attention)))
            }
                
        return attention_analysis

    
    def get_feature_importance(self) -> Dict[str, float]:
        if self.feature_importance is None:
            return {"error": "No feature importance available. Run SHAP analysis first."}
        return self.feature_importance
    
    def save_interpretability_report(self, filename: str = None):
        report_data = []
        attention_analysis = self.get_attention_analysis()
        feature_importance = self.get_feature_importance()
        
        if "error" not in attention_analysis:
            if "word_attention" in attention_analysis:
                for feature, attention_score in attention_analysis["word_attention"].items():
                    importance_score = feature_importance.get(feature, 0.0) if "error" not in feature_importance else 0.0
                    report_data.append({
                        'feature': feature,
                        'attention_score': attention_score,
                        'shap_importance': importance_score,
                        'combined_score': (attention_score + importance_score) / 2
                    })
        
        if not report_data and "error" not in feature_importance:
            for feature, importance in feature_importance.items():
                report_data.append({
                    'feature': feature,
                    'attention_score': 0.0,
                    'shap_importance': importance,
                    'combined_score': importance
                })
        
        if report_data:
            df = pd.DataFrame(report_data)
            df = df.sort_values('combined_score', ascending=False)
            filename = filename or build_run_output_path("reports", "interpretability_report.csv")
            df.to_csv(filename, index=False)
            logger.info(f"Interpretability report saved as {filename}")
        else:
            logger.warning("No interpretability data available to save")
    
class CNNClassifier(EyetrackingClassifier):
    def initialize_model(self, input_size: int, config):
        # self.conv1 = nn.Conv1d(
        #     input_size,
        #     config["conv1_channels"],
        #     config["conv1_kernel"],
        padding=config["conv1_kernel"] // 2,
        # )
        # self.conv2 = nn.Conv1d(
        #     config["conv1_channels"],
        #     config["conv2_channels"],
        #     config["conv2_kernel"],
        padding=config["conv2_kernel"] // 2,
        # )
        # self.linear1 = nn.Linear(config["conv2_channels"], config["linear1_out"])
        # self.linear2 = nn.Linear(config["linear1_out"], config["output_size"])  # 杈撳嚭绫诲埆鏁伴噺
        # # 鏍规嵁閰嶇疆鎺у埗dropout
        # dropout_rate = config["dropout"] if configs.use_dropout else 0.0
        # self.dropout = nn.Dropout(dropout_rate)
        hidden_dim = config.get("hidden_dim", 64)
        kernel_size = config.get("conv_kernel_size", 3)
        fc_dropout = config.get("fc_dropout", 0.3) if configs.use_dropout else 0.0
        fc_hidden_dim1 = config.get("fc_hidden_dim1", 50)
        fc_hidden_dim2 = config.get("fc_hidden_dim2", 20)
        
        self.conv_model = nn.Sequential(
            nn.Conv1d(
                in_channels=input_size,
                out_channels=hidden_dim,
                kernel_size=kernel_size,
            ),  # 杈撳嚭: (batch_size, hidden_dim, seq_len - kernel_size + 1)
            nn.ReLU(),
            nn.Conv1d(
                in_channels=hidden_dim, 
                out_channels=hidden_dim, 
                kernel_size=kernel_size
            ),  # 杈撳嚭: (batch_size, hidden_dim, seq_len - 2*(kernel_size-1))
            nn.ReLU(),
            nn.Conv1d(
                in_channels=hidden_dim, 
                out_channels=hidden_dim, 
                kernel_size=kernel_size
            ),  # 杈撳嚭: (batch_size, hidden_dim, seq_len - 3*(kernel_size-1))
            nn.ReLU(),
            nn.MaxPool1d(
                kernel_size=config.get("pooling_kernel_size", 2)
            ),  # 杈撳嚭: (batch_size, hidden_dim, (seq_len - 3*(kernel_size-1)) // 2)
            nn.Dropout(fc_dropout),
            nn.Flatten(),  # 杈撳嚭: (batch_size, hidden_dim * ((seq_len - 3*(kernel_size-1)) // 2))
        )
        
        seq_len = config.get("max_seq_len", 100)  # 榛樿搴忓垪闀垮害
        conv_output_size = hidden_dim * ((seq_len - 3*(kernel_size-1)) // 2)
        
        self.fc = nn.Sequential(
            nn.Linear(conv_output_size, fc_hidden_dim1),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(fc_hidden_dim1, fc_hidden_dim2),
            nn.ReLU(),
            nn.Linear(fc_hidden_dim2, config["output_size"]),
        )

    def forward(self, input: torch.Tensor, pretrain: bool = False) -> torch.Tensor:
        # input = input.permute((0, 2, 1))
        # conv1_output = self.conv1(input)
        # maxpool1_output = F.relu(F.max_pool1d(conv1_output, 3))
        # conv2_output = self.conv2(maxpool1_output)
        # maxpool2_output = F.relu(
        #     F.max_pool1d(conv2_output, conv2_output.size(2))
        # ).squeeze(2)
        # linear1_output = F.relu(self.linear1(maxpool2_output))
        # linear1_output = self.dropout(linear1_output)
        # linear2_output = self.linear2(linear1_output)  # 杈撳嚭 logits
        # return linear2_output

        input = input.permute(0, 2, 1)
        hidden_representations = self.conv_model(input)
        output = self.fc(hidden_representations)
        return output

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


def aggregate_per_subject(subjs, y_preds, y_preds_class, y_trues):
    if not (len(subjs) == len(y_preds_class) == len(y_preds) == len(y_trues)):
        raise ValueError(
            "Length mismatch before subject aggregation: "
            f"subjs={len(subjs)}, y_preds={len(y_preds)}, "
            f"y_preds_class={len(y_preds_class)}, y_trues={len(y_trues)}"
        )
    if len(subjs) == 0:
        logger.warning("aggregate_per_subject received empty inputs; returning empty outputs.")
        return np.array([]), [], [], []

    y_preds = np.array(y_preds)
    y_preds_class = np.array(y_preds_class)
    y_trues = np.array(y_trues)

    processed_subjs = []
    for s in subjs:
        if torch.is_tensor(s):
            if s.dim() == 0:
                processed_subjs.append(s.unsqueeze(0).cpu().numpy())
            else:
                processed_subjs.append(s.cpu().numpy())
        elif isinstance(s, (int, float, np.integer, np.floating)):
            processed_subjs.append(np.array([s]))
        elif isinstance(s, np.ndarray):
            processed_subjs.append(s)
        else:
            logger.warning(f"Unexpected type for subject: {type(s)}, value: {s}")
            processed_subjs.append(np.array([s]))

    if len(processed_subjs) == 0:
        logger.warning("No processed subject arrays available for aggregation; returning empty outputs.")
        return np.array([]), [], [], []

    subjs = np.concatenate(processed_subjs)

    y_preds_subj = []
    y_preds_class_subj = []
    y_trues_subj = []
    subjs_subj = np.unique(subjs)

    for subj in subjs_subj:
        if isinstance(subj, np.ndarray):
            subj = subj.item()

        mask = subjs == subj
        if mask.sum() == 0:
            logger.warning(f"No samples found for subject {subj}")
            continue

        y_pred_subj = y_preds[mask]
        y_true_subj = y_trues[mask]

        unique_labels = np.unique(y_true_subj)
        if len(unique_labels) != 1:
            logger.warning(f"Multiple labels found for subject {subj}: {unique_labels}")
            y_trues_subj.append(int(np.bincount(y_true_subj.astype(int)).argmax()))
        else:
            y_trues_subj.append(int(unique_labels.item()))

        mean_probs = np.mean(y_pred_subj, axis=0)
        y_preds_subj.append(mean_probs.tolist())
        y_preds_class_subj.append(int(np.argmax(mean_probs)))

    return subjs_subj, y_preds_subj, y_preds_class_subj, y_trues_subj

def get_sentence_predictions_from_data(model, data: EyetrackingDataset, device: str = "cpu"):
    """Collect sentence-level predictions with basic metadata for export."""
    model.to(device)
    model.eval()
    loader = torch.utils.data.DataLoader(data)

    sentence_predictions = []
    sentence_true_labels = []
    sentence_subjects = []
    sentence_info = []

    with torch.no_grad():
        for batch_idx, (X, y, subj) in enumerate(loader):
            X = X.to(device)
            y = y.to(device)

            if data.batch_subjects and X.dim() == 4:
                batch_size, num_sentences, time_steps, features = X.shape
                X_flat = X.view(batch_size * num_sentences, time_steps, features)
                y_pred_flat = torch.softmax(model(X_flat, pretrain=False), dim=1)
                y_pred = y_pred_flat.view(batch_size, num_sentences, -1)

                for subj_idx in range(batch_size):
                    for sent_idx in range(num_sentences):
                        sentence_X = X[subj_idx, sent_idx]
                        if sentence_X.count_nonzero() == 0:
                            continue
                        sentence_predictions.append(y_pred[subj_idx, sent_idx].cpu().numpy())
                        sentence_true_labels.append(int(y[subj_idx].item()) if y.dim() > 1 else int(y[subj_idx].item()))
                        sentence_subjects.append(subj[subj_idx].item() if torch.is_tensor(subj[subj_idx]) else subj[subj_idx])
                        sentence_info.append(
                            {
                                "prediction_type": "sentence",
                                "batch_idx": batch_idx,
                                "sample_idx_in_batch": subj_idx,
                                "text_id": None,
                                "sentence_id": sent_idx,
                            }
                        )
            else:
                y_pred = torch.softmax(model._predict(X, subj_mean=False), dim=1)
                for sample_idx in range(y_pred.shape[0]):
                    sentence_predictions.append(y_pred[sample_idx].cpu().numpy())
                    sentence_true_labels.append(int(y[sample_idx].item()) if y.dim() > 1 else int(y[sample_idx].item()))
                    sentence_subjects.append(subj[sample_idx].item() if torch.is_tensor(subj[sample_idx]) else subj[sample_idx])
                    sentence_info.append(
                        {
                            "prediction_type": "sentence",
                            "batch_idx": batch_idx,
                            "sample_idx_in_batch": sample_idx,
                            "text_id": None,
                            "sentence_id": None,
                        }
                    )

    return {
        "predictions": sentence_predictions,
        "true_labels": sentence_true_labels,
        "subjects": sentence_subjects,
        "info": sentence_info,
    }


def get_both_level_predictions(model, data: EyetrackingDataset, device: str = "cpu"):
    """Return sentence-level and subject-level predictions."""
    sentence_results = get_sentence_predictions_from_data(model, data, device)
    subj_predictions, subj_true_labels, subj_pred_classes, subj_list = model.predict_probs(
        data, device, per_subj=True
    )
    if subj_predictions is None:
        subj_predictions, subj_true_labels, subj_pred_classes, subj_list = [], [], [], []
    return {
        "sentence_level": sentence_results,
        "subject_level": {
            "predictions": subj_predictions,
            "true_labels": subj_true_labels,
            "predicted_classes": subj_pred_classes,
            "subjects": subj_list,
        },
    }
