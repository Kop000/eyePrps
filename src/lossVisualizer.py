"""
Training visualization module for eye tracking models
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import os
from datetime import datetime
from result_paths import get_run_output_dir
class TrainingVisualizer:
    """Visualizer for training progress and metrics with multi-fold support"""
    
    def __init__(self, save_dir: str = "training_plots"):
        if os.path.isabs(save_dir) or os.path.sep in save_dir or "/" in save_dir:
            self.save_dir = save_dir
        else:
            current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.save_dir = get_run_output_dir("plots", f"{current_time}_{save_dir}")
        # 存储每个fold的训练数据
        self.fold_data = {}
        self.current_fold = 0
        
        # Create save directory if it doesn't exist
        os.makedirs(self.save_dir, exist_ok=True)
    
    def add_epoch_data(self, epoch: int, train_loss: float, dev_loss: Optional[float] = None, 
                      dev_accuracy: Optional[float] = None, learning_rate: Optional[float] = None,
                      fold: Optional[int] = None):
        """Add data for one epoch with fold support"""
        fold_key = fold if fold is not None else self.current_fold
        
        if fold_key not in self.fold_data:
            self.fold_data[fold_key] = {
                'epochs': [],
                'train_losses': [],
                'dev_losses': [],
                'dev_accuracies': [],
                'learning_rates': []
            }
        elif epoch == 0 and len(self.fold_data[fold_key]['epochs']) > 0:
            # New training session reuses the same fold key; clear stale data.
            self.fold_data[fold_key] = {
                'epochs': [],
                'train_losses': [],
                'dev_losses': [],
                'dev_accuracies': [],
                'learning_rates': []
            }
        
        self.fold_data[fold_key]['epochs'].append(epoch)
        self.fold_data[fold_key]['train_losses'].append(train_loss)
        self.fold_data[fold_key]['dev_losses'].append(dev_loss if dev_loss is not None else np.nan)
        self.fold_data[fold_key]['dev_accuracies'].append(dev_accuracy if dev_accuracy is not None else np.nan)
        self.fold_data[fold_key]['learning_rates'].append(learning_rate if learning_rate is not None else np.nan)
    
    def set_current_fold(self, fold: int):
        """Set the current fold for data recording"""
        self.current_fold = fold
    
    def reset_fold_data(self, fold: Optional[int] = None):
        """Reset data for a specific fold or current fold"""
        fold_key = fold if fold is not None else self.current_fold
        if fold_key in self.fold_data:
            del self.fold_data[fold_key]
            print(f"Fold {fold_key} data has been reset")
    
    def plot_training_progress(self, figsize: tuple = (16, 12)):
        """Create comprehensive training progress plot with separate subplot for each fold"""
        if not self.fold_data:
            print("No training data available to plot.")
            return None
        
        n_folds = len(self.fold_data)
        
        # 为每个fold创建单独的图表，而不是所有fold挤在一张图上
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            # 为每个fold创建2x2的子图布局
            fig, axes = plt.subplots(2, 2, figsize=figsize)
            axes = axes.flatten()  # 展平以便遍历
            
            epochs = data['epochs']
            
            # 定义颜色方案 - 每个fold使用不同的颜色
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                     '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
            fold_color = colors[fold_idx % len(colors)]
            
            # Plot 1: Training and Development Loss (线性尺度)
            ax1 = axes[0]
            ax1.plot(epochs, data['train_losses'], color=fold_color, 
                    label='Train Loss', linewidth=2, alpha=0.8)
            
            # Plot development loss if available
            dev_losses = data['dev_losses']
            if not all(np.isnan(dev_losses)):
                valid_dev_epochs = [epochs[i] for i, loss in enumerate(dev_losses) if not np.isnan(loss)]
                valid_dev_losses = [loss for loss in dev_losses if not np.isnan(loss)]
                ax1.plot(valid_dev_epochs, valid_dev_losses, color=fold_color, 
                        linestyle='--', label='Dev Loss', linewidth=2, alpha=0.8)
            
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title(f'Fold {fold} - Training Progress')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Training and Development Loss (对数尺度)
            ax2 = axes[1]
            ax2.semilogy(epochs, data['train_losses'], color=fold_color, 
                        label='Train Loss', linewidth=2, alpha=0.8)
            
            # Plot development loss if available
            if not all(np.isnan(dev_losses)):
                valid_dev_epochs = [epochs[i] for i, loss in enumerate(dev_losses) if not np.isnan(loss)]
                valid_dev_losses = [loss for loss in dev_losses if not np.isnan(loss)]
                ax2.semilogy(valid_dev_epochs, valid_dev_losses, color=fold_color, 
                            linestyle='--', label='Dev Loss', linewidth=2, alpha=0.8)
            
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss (log scale)')
            ax2.set_title(f'Fold {fold} - Loss (Log Scale)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: Development Accuracy (if available)
            ax3 = axes[2]
            dev_accuracies = data['dev_accuracies']
            if not all(np.isnan(dev_accuracies)):
                valid_acc_epochs = [epochs[i] for i, acc in enumerate(dev_accuracies) if not np.isnan(acc)]
                valid_accuracies = [acc for acc in dev_accuracies if not np.isnan(acc)]
                ax3.plot(valid_acc_epochs, valid_accuracies, color=fold_color, 
                        label='Dev Accuracy', linewidth=2, alpha=0.8)
                ax3.set_xlabel('Epoch')
                ax3.set_ylabel('Accuracy')
                ax3.set_title(f'Fold {fold} - Accuracy')
                ax3.legend()
                ax3.grid(True, alpha=0.3)
            else:
                ax3.text(0.5, 0.5, 'No accuracy data', ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title(f'Fold {fold} - Accuracy')
            
            # Plot 4: Learning Rate (if available)
            ax4 = axes[3]
            learning_rates = data['learning_rates']
            if not all(np.isnan(learning_rates)):
                valid_lr_epochs = [epochs[i] for i, lr in enumerate(learning_rates) if not np.isnan(lr)]
                valid_lrs = [lr for lr in learning_rates if not np.isnan(lr)]
                ax4.plot(valid_lr_epochs, valid_lrs, color=fold_color, linewidth=2)
                ax4.set_xlabel('Epoch')
                ax4.set_ylabel('Learning Rate')
                ax4.set_title(f'Fold {fold} - Learning Rate')
                ax4.set_yscale('log')
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, 'No learning rate data', ha='center', va='center', transform=ax4.transAxes)
                ax4.set_title(f'Fold {fold} - Learning Rate')
            
            plt.tight_layout()
            
            # Save the plot for each fold separately
            plot_path = os.path.join(self.save_dir, f'training_progress_fold_{fold}.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        
        # 额外创建一个汇总图表，显示所有fold的train和dev损失对比
        self._plot_combined_loss_comparison()
        
        return None
    
    def _plot_combined_loss_comparison(self, figsize: tuple = (12, 8)):
        """创建所有fold的train和dev损失对比图"""
        if len(self.fold_data) < 2:
            return  # 只有一个fold时不需要对比图
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 定义颜色方案
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                 '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        
        # Plot 1: 所有fold的训练损失对比
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            epochs = data['epochs']
            color = colors[fold_idx % len(colors)]
            ax1.plot(epochs, data['train_losses'], color=color, 
                    label=f'Fold {fold} Train', linewidth=2, alpha=0.8)
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Training Loss')
        ax1.set_title('Training Loss Comparison Across Folds')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: 所有fold的验证损失对比
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            epochs = data['epochs']
            dev_losses = data['dev_losses']
            if not all(np.isnan(dev_losses)):
                valid_dev_epochs = [epochs[i] for i, loss in enumerate(dev_losses) if not np.isnan(loss)]
                valid_dev_losses = [loss for loss in dev_losses if not np.isnan(loss)]
                color = colors[fold_idx % len(colors)]
                ax2.plot(valid_dev_epochs, valid_dev_losses, color=color, 
                        label=f'Fold {fold} Dev', linewidth=2, alpha=0.8)
        
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Validation Loss')
        ax2.set_title('Validation Loss Comparison Across Folds')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the combined comparison plot
        plot_path = os.path.join(self.save_dir, 'training_loss_comparison_across_folds.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    
    def plot_loss_curves(self, figsize: tuple = (12, 8)):
        """Plot loss curves with each fold in its own figure"""
        if not self.fold_data:
            print("No training data available to plot.")
            return None
        
        # 为每个fold创建单独的图表
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            fig, ax = plt.subplots(figsize=figsize)
            
            epochs = data['epochs']
            
            # 定义颜色方案 - 每个fold使用不同的颜色
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                     '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
            fold_color = colors[fold_idx % len(colors)]
            
            # Plot training loss
            ax.plot(epochs, data['train_losses'], color=fold_color, 
                    label='Train Loss', linewidth=2, alpha=0.8)
            
            # Plot development loss if available
            dev_losses = data['dev_losses']
            if not all(np.isnan(dev_losses)):
                valid_dev_epochs = [epochs[i] for i, loss in enumerate(dev_losses) if not np.isnan(loss)]
                valid_dev_losses = [loss for loss in dev_losses if not np.isnan(loss)]
                ax.plot(valid_dev_epochs, valid_dev_losses, color=fold_color, 
                        linestyle='--', linewidth=2, alpha=0.8, label='Dev Loss')
            
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title(f'Fold {fold} - Training and Validation Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save the plot for each fold separately
            plot_path = os.path.join(self.save_dir, f'loss_curves_fold_{fold}.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        
        # 额外创建一个汇总图表，显示所有fold的损失对比
        self._plot_combined_loss_summary()
        
        return None
    
    def _plot_combined_loss_summary(self, figsize: tuple = (14, 10)):
        """创建所有fold的损失汇总对比图"""
        if len(self.fold_data) < 2:
            return  # 只有一个fold时不需要汇总图
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        
        # 定义颜色方案
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                 '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        
        # Plot 1: 所有fold的训练损失对比（线性尺度）
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            epochs = data['epochs']
            color = colors[fold_idx % len(colors)]
            ax1.plot(epochs, data['train_losses'], color=color, 
                    label=f'Fold {fold}', linewidth=2, alpha=0.8)
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Training Loss')
        ax1.set_title('Training Loss - All Folds (Linear)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: 所有fold的验证损失对比（线性尺度）
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            epochs = data['epochs']
            dev_losses = data['dev_losses']
            if not all(np.isnan(dev_losses)):
                valid_dev_epochs = [epochs[i] for i, loss in enumerate(dev_losses) if not np.isnan(loss)]
                valid_dev_losses = [loss for loss in dev_losses if not np.isnan(loss)]
                color = colors[fold_idx % len(colors)]
                ax2.plot(valid_dev_epochs, valid_dev_losses, color=color, 
                        label=f'Fold {fold}', linewidth=2, alpha=0.8)
        
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Validation Loss')
        ax2.set_title('Validation Loss - All Folds (Linear)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: 所有fold的训练损失对比（对数尺度）
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            epochs = data['epochs']
            color = colors[fold_idx % len(colors)]
            ax3.semilogy(epochs, data['train_losses'], color=color, 
                        label=f'Fold {fold}', linewidth=2, alpha=0.8)
        
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Training Loss (log scale)')
        ax3.set_title('Training Loss - All Folds (Log)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: 所有fold的验证损失对比（对数尺度）
        for fold_idx, (fold, data) in enumerate(self.fold_data.items()):
            epochs = data['epochs']
            dev_losses = data['dev_losses']
            if not all(np.isnan(dev_losses)):
                valid_dev_epochs = [epochs[i] for i, loss in enumerate(dev_losses) if not np.isnan(loss)]
                valid_dev_losses = [loss for loss in dev_losses if not np.isnan(loss)]
                color = colors[fold_idx % len(colors)]
                ax4.semilogy(valid_dev_epochs, valid_dev_losses, color=color, 
                            label=f'Fold {fold}', linewidth=2, alpha=0.8)
        
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Validation Loss (log scale)')
        ax4.set_title('Validation Loss - All Folds (Log)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the combined summary plot
        plot_path = os.path.join(self.save_dir, 'loss_summary_all_folds.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    
    def plot_final_comparison(self):
        """Generate only aggregated comparison plots (memory-friendly for smash mode)."""
        if not self.fold_data:
            print("No training data available to plot.")
            return None

        self._plot_combined_loss_comparison()
        self._plot_combined_loss_summary()
        return None

    def print_summary(self):
        """Print a summary of the training progress with multi-fold support"""
        if not self.fold_data:
            print("No training data available.")
            return
        
        print("\n=== Multi-Fold Training Summary ===")
        print(f"Total folds: {len(self.fold_data)}")
        
        for fold, data in self.fold_data.items():
            print(f"\n--- Fold {fold} ---")
            print(f"Total epochs: {len(data['epochs'])}")
            
            if data['train_losses']:
                final_train_loss = data['train_losses'][-1]
                print(f"Final training loss: {final_train_loss:.4f}")
            
            dev_losses = [loss for loss in data['dev_losses'] if not np.isnan(loss)]
            if dev_losses:
                final_dev_loss = dev_losses[-1]
                print(f"Final dev loss: {final_dev_loss:.4f}")
            
            dev_accuracies = [acc for acc in data['dev_accuracies'] if not np.isnan(acc)]
            if dev_accuracies:
                final_dev_acc = dev_accuracies[-1]
                print(f"Final dev accuracy: {final_dev_acc:.4f}")
        print("===============================\n")
    
    def clear_all_data(self):
        """Clear all fold data"""
        self.fold_data.clear()
        print("All fold data has been cleared")
    
    def save_training_data(self, filename: str = "training_loss_table.csv"):
        """Save all fold/epoch training records as a flat table (CSV/Excel)."""
        if not self.fold_data:
            print("No training data available.")
            return None

        rows = []
        for fold, data in self.fold_data.items():
            epochs = data.get("epochs", [])
            train_losses = data.get("train_losses", [])
            dev_losses = data.get("dev_losses", [])
            dev_accuracies = data.get("dev_accuracies", [])
            learning_rates = data.get("learning_rates", [])

            for idx in range(len(epochs)):
                rows.append(
                    {
                        "fold": fold,
                        "epoch": int(epochs[idx]),
                        "train_loss": float(train_losses[idx]) if idx < len(train_losses) else np.nan,
                        "dev_loss": float(dev_losses[idx]) if idx < len(dev_losses) and not np.isnan(dev_losses[idx]) else np.nan,
                        "dev_accuracy": float(dev_accuracies[idx]) if idx < len(dev_accuracies) and not np.isnan(dev_accuracies[idx]) else np.nan,
                        "learning_rate": float(learning_rates[idx]) if idx < len(learning_rates) and not np.isnan(learning_rates[idx]) else np.nan,
                    }
                )

        df = pd.DataFrame(rows).sort_values(["fold", "epoch"]).reset_index(drop=True)
        filepath = os.path.join(self.save_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"Training data saved to {filepath}")

        excel_path = os.path.join(self.save_dir, filename.replace(".csv", ".xlsx"))
        try:
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="all_folds", index=False)
                for fold in sorted(df["fold"].unique()):
                    df[df["fold"] == fold].to_excel(writer, sheet_name=f"fold_{fold}", index=False)
            print(f"Training data (Excel) saved to {excel_path}")
        except Exception as e:
            print(f"Excel export skipped: {e}")
        return filepath

    def save_fold_summary_table(self, fold: int, filename: Optional[str] = None):
        """Save one fold's epoch summary table: epoch/train_loss/dev_loss/learning_rate."""
        if fold not in self.fold_data:
            print(f"No training data found for fold {fold}.")
            return None

        data = self.fold_data[fold]
        epochs = data.get("epochs", [])
        train_losses = data.get("train_losses", [])
        dev_losses = data.get("dev_losses", [])
        learning_rates = data.get("learning_rates", [])

        rows = []
        for idx in range(len(epochs)):
            rows.append(
                {
                    "epoch": int(epochs[idx]),
                    "train_loss": float(train_losses[idx]) if idx < len(train_losses) else np.nan,
                    "dev_loss": float(dev_losses[idx]) if idx < len(dev_losses) and not np.isnan(dev_losses[idx]) else np.nan,
                    "learning_rate": float(learning_rates[idx]) if idx < len(learning_rates) and not np.isnan(learning_rates[idx]) else np.nan,
                }
            )

        df = pd.DataFrame(rows).sort_values(["epoch"]).reset_index(drop=True)
        resolved_filename = filename or f"fold_{fold}_train_dev_lr_summary.csv"
        filepath = os.path.join(self.save_dir, resolved_filename)
        df.to_csv(filepath, index=False)
        print(f"Fold summary saved to {filepath}")
        return filepath
    
    def load_training_data(self, filename: str = "training_data.npy"):
        """Load training data from file with multi-fold support"""
        filepath = os.path.join(self.save_dir, filename)
        self.fold_data = np.load(filepath, allow_pickle=True).item()
        print(f"Training data loaded from {filepath}")
