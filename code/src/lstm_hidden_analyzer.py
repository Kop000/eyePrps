"""
LSTM隐藏状态分析模块
提供LSTM隐藏状态ht的捕获、变化率计算和可视化功能
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, List, Any, Optional, Tuple
import os
from logger_config import logger
from datetime import datetime


class LSTMOutputManager:
    """LSTM输出管理器 - 负责在每个run的最后一次折叠时保存每个人的lstm_output"""
    
    def __init__(self):
        self.lstm_outputs_accumulated = {}  # 累积的LSTM输出
        self.current_run = None
        self.current_fold = None
        self.total_folds = None
    
    def set_run_context(self, run: int, current_fold: int, total_folds: int):
        """设置当前运行上下文"""
        self.current_run = run
        self.current_fold = current_fold
        self.total_folds = total_folds
        
        # 如果是新的run，清空累积的输出
        if run not in self.lstm_outputs_accumulated:
            self.lstm_outputs_accumulated[run] = {}
    
    def should_save_outputs(self) -> bool:
        """判断是否应该保存LSTM输出（最后一次折叠时）"""
        return (self.current_fold is not None and 
                self.total_folds is not None and 
                self.current_fold == self.total_folds - 1)
    
    def accumulate_lstm_outputs(self, model: nn.Module):
        """累积LSTM输出"""
        if not hasattr(model, 'lstm_outputs') or not model.lstm_outputs:
            return
        
        if self.current_run is None:
            logger.warning("No run context set for LSTM output accumulation")
            return
        
        # 累积当前fold的LSTM输出
        for key, output in model.lstm_outputs.items():
            if key not in self.lstm_outputs_accumulated[self.current_run]:
                self.lstm_outputs_accumulated[self.current_run][key] = []
            self.lstm_outputs_accumulated[self.current_run][key].append(output)
    
    def save_lstm_outputs_for_run(self, output_dir: str = "./data/lstm_outputs/") -> List[str]:
        """保存当前run的LSTM输出"""
        if self.current_run is None or self.current_run not in self.lstm_outputs_accumulated:
            logger.warning(f"No LSTM outputs available for run {self.current_run}")
            return []
        
        if not self.should_save_outputs():
            logger.info(f"Skipping LSTM output save for run {self.current_run}, fold {self.current_fold} (not the last fold)")
            return []
        
        saved_files = []
        run_outputs = self.lstm_outputs_accumulated[self.current_run]
        
        if not run_outputs:
            logger.warning(f"No LSTM outputs accumulated for run {self.current_run}")
            return []
        
        # 创建输出目录
        run_dir = os.path.join(output_dir, f"run_{self.current_run}")
        os.makedirs(run_dir, exist_ok=True)
        
        logger.info(f"Saving LSTM outputs for run {self.current_run} (last fold: {self.current_fold})")
        
        for subject_text_id, outputs_list in run_outputs.items():
            if not outputs_list:
                continue
                
            # 取最后一次fold的输出（应该是最准确的）
            lstm_output = outputs_list[-1]  # 最后一个fold的输出
            
            # lstm_output形状为 (batch_size, sequence_length, hidden_size * 2)
            batch_size, sequence_length, hidden_dim = lstm_output.shape
            
            # 将3D张量转换为2D表格 (句子*词语, hidden_size)
            lstm_output_2d = lstm_output.reshape(-1, hidden_dim)
            
            # 创建DataFrame
            columns = [f"hidden_dim_{i}" for i in range(hidden_dim)]
            df = pd.DataFrame(lstm_output_2d.numpy(), columns=columns)
            
            # 添加句子和词语索引
            sentence_indices = []
            word_indices = []
            for sentence_idx in range(batch_size):
                for word_idx in range(sequence_length):
                    sentence_indices.append(sentence_idx)
                    word_indices.append(word_idx)
            
            df['sentence_index'] = sentence_indices
            df['word_index'] = word_indices
            df['subject_text_id'] = subject_text_id
            df['run'] = self.current_run
            df['fold'] = self.current_fold
            
            # 保存文件
            filename = os.path.join(run_dir, f"{subject_text_id}_lstm_output.csv")
            df.to_csv(filename, index=False)
            saved_files.append(filename)
            
            logger.info(f"LSTM output saved for {subject_text_id}: {filename}")
        
        logger.info(f"Saved {len(saved_files)} LSTM output files for run {self.current_run}")
        return saved_files


class LSTMHiddenStateAnalyzer:
    """LSTM隐藏状态分析器"""
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.hidden_states = []  # 存储捕获的隐藏状态
        self.output_manager = LSTMOutputManager()  # 新增LSTM输出管理器
    
    def analyze_hidden_states(self, data_loader, device, run: int = 0, fold: int = 0, total_folds: int = 5):
        """
        分析LSTM隐藏状态
        """
        logger.info(f"开始分析LSTM隐藏状态 - Run {run}, Fold {fold}")
        self.model.eval()
        self.hidden_states = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # DataLoader 可能返回 dict 或 tuple/list (X, y, subj)
                try:
                    if isinstance(batch, dict):
                        inputs = batch.get('input_ids') or batch.get('inputs') or batch.get('X')
                        attention_mask = batch.get('attention_mask', None)
                        labels = batch.get('labels', None)
                    else:
                        # tuple/list 常见格式: (X, y, subj) 或 (X, y)
                        if isinstance(batch, (tuple, list)):
                            if len(batch) >= 1:
                                inputs = batch[0]
                            else:
                                raise ValueError("Batch tuple/list has no input tensor")
                            attention_mask = None
                            labels = batch[1] if len(batch) >= 2 else None
                        else:
                            raise ValueError("Unsupported batch type for LSTM hidden analysis")
                    # 确保 inputs 是 Tensor 并移动到 device
                    if not isinstance(inputs, torch.Tensor):
                        inputs = torch.tensor(inputs)
                    inputs = inputs.to(device)
                except Exception as e:
                    logger.error(f"Unable to unpack batch {batch_idx}: {e}")
                    continue

                try:
                    # 使用模型的前向方法（大多数模型只需要 inputs）
                    outputs = None
                    try:
                        outputs = self.model(inputs)
                    except TypeError:
                        # 如果模型需要两个参数，尝试传递 attention_mask（若存在）
                        if attention_mask is not None:
                            outputs = self.model(inputs, attention_mask)
                        else:
                            outputs = self.model(inputs)
                    # 获取隐藏状态（若模型提供）
                    hidden_states = None
                    try:
                        hidden_states = self.model.get_hidden_state()
                    except Exception:
                        # 如果模型没有该方法，尝试从 outputs 推断（例如 LSTM 返回 tuple）
                        if isinstance(outputs, tuple) and len(outputs) >= 2:
                            # LSTM 返回 (output, (h_n, c_n))
                            maybe_hidden = outputs[1][0] if isinstance(outputs[1], tuple) else None
                            hidden_states = maybe_hidden
                    if hidden_states is not None:
                        self.hidden_states.append(hidden_states.cpu())
                    if batch_idx % 10 == 0:
                        logger.info(f"处理批次 {batch_idx}, 隐藏状态形状: {getattr(hidden_states, 'shape', 'None')}")
                except Exception as e:
                    logger.error(f"处理批次 {batch_idx} 时出错: {e}")
                    continue
    
    def _analyze_hidden_state_dynamics(self) -> Dict[str, Any]:
        """分析隐藏状态动态变化"""
        results = {}
        
        # 合并所有批次的隐藏状态
        all_hidden_states = []
        for batch_hidden in self.hidden_states:
            # batch_hidden形状: (num_layers * num_directions, batch_size, hidden_size)
            # 取最后一个时间步的隐藏状态
            if batch_hidden.dim() == 3:
                # 双向LSTM: (2, batch_size, hidden_size)
                # 合并双向隐藏状态
                if batch_hidden.size(0) == 2:  # 双向
                    combined_hidden = torch.cat([batch_hidden[0], batch_hidden[1]], dim=1)
                    all_hidden_states.append(combined_hidden)
                else:
                    all_hidden_states.append(batch_hidden.squeeze(0))
        
        if not all_hidden_states:
            return {"error": "No valid hidden states to analyze"}
        
        # 合并所有隐藏状态
        hidden_tensor = torch.cat(all_hidden_states, dim=0)  # (total_samples, hidden_size*2)
        hidden_np = hidden_tensor.numpy()
        
        # 计算变化率（相邻样本之间的差异）
        change_rates = np.abs(np.diff(hidden_np, axis=0))
        
        # 统计分析
        results["hidden_state_stats"] = {
            "mean_hidden_state": float(np.mean(hidden_np)),
            "std_hidden_state": float(np.std(hidden_np)),
            "min_hidden_state": float(np.min(hidden_np)),
            "max_hidden_state": float(np.max(hidden_np)),
            "total_samples": hidden_np.shape[0],
            "hidden_dimension": hidden_np.shape[1]
        }
        
        results["change_rate_stats"] = {
            "mean_change_rate": float(np.mean(change_rates)),
            "std_change_rate": float(np.std(change_rates)),
            "max_change_rate": float(np.max(change_rates)),
            "min_change_rate": float(np.min(change_rates)),
            "total_changes": change_rates.shape[0]
        }
        
        # 时间维度分析（按样本序列）
        results["temporal_analysis"] = self._analyze_temporal_dynamics(hidden_np, change_rates)
        
        # 隐藏维度分析（按特征维度）
        results["dimension_analysis"] = self._analyze_dimension_dynamics(hidden_np, change_rates)
        
        return results
    
    def _analyze_temporal_dynamics(self, hidden_states: np.ndarray, change_rates: np.ndarray) -> Dict[str, Any]:
        """分析时间维度的动态变化"""
        # 计算每个时间步的总体变化
        temporal_changes = np.mean(change_rates, axis=1)  # 每个样本的平均变化率
        
        return {
            "temporal_change_mean": float(np.mean(temporal_changes)),
            "temporal_change_std": float(np.std(temporal_changes)),
            "temporal_change_trend": self._calculate_trend(temporal_changes),
            "volatility_index": float(np.std(temporal_changes) / np.mean(temporal_changes) if np.mean(temporal_changes) != 0 else 0),
            "peak_change_position": int(np.argmax(temporal_changes)),
            "peak_change_value": float(np.max(temporal_changes))
        }
    
    def _analyze_dimension_dynamics(self, hidden_states: np.ndarray, change_rates: np.ndarray) -> Dict[str, Any]:
        """分析隐藏维度的动态变化"""
        # 计算每个隐藏维度的平均激活和变化率
        dimension_means = np.mean(hidden_states, axis=0)
        dimension_changes = np.mean(change_rates, axis=0)
        
        # 找出最活跃的维度
        most_active_dims = np.argsort(dimension_means)[-5:][::-1]  # 前5个最活跃维度
        most_changing_dims = np.argsort(dimension_changes)[-5:][::-1]  # 前5个变化最大维度
        
        return {
            "dimension_means": {f"dim_{i}": float(val) for i, val in enumerate(dimension_means)},
            "dimension_changes": {f"dim_{i}": float(val) for i, val in enumerate(dimension_changes)},
            "most_active_dimensions": [int(dim) for dim in most_active_dims],
            "most_changing_dimensions": [int(dim) for dim in most_changing_dims],
            "dimension_correlation": float(np.corrcoef(dimension_means, dimension_changes)[0, 1])
        }
    
    def _calculate_trend(self, values: np.ndarray) -> str:
        """计算变化趋势"""
        if len(values) < 2:
            return "insufficient_data"
        
        # 简单线性趋势判断
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.01:
            return "increasing"
        elif slope < -0.01:
            return "decreasing"
        else:
            return "stable"
    
    def plot_hidden_state_curves(self, output_path: str = None, max_samples: int = 100):
        """绘制隐藏状态变化曲线图"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            if not self.hidden_states:
                logger.warning("No hidden states to plot")
                return []
            
            # 合并隐藏状态
            all_hidden_states = []
            for batch_hidden in self.hidden_states:
                if batch_hidden.dim() == 3 and batch_hidden.size(0) == 2:  # 双向
                    combined_hidden = torch.cat([batch_hidden[0], batch_hidden[1]], dim=1)
                    all_hidden_states.append(combined_hidden)
                else:
                    all_hidden_states.append(batch_hidden.squeeze(0))
            
            hidden_tensor = torch.cat(all_hidden_states, dim=0)
            hidden_np = hidden_tensor.numpy()
            
            # 限制样本数量
            if hidden_np.shape[0] > max_samples:
                hidden_np = hidden_np[:max_samples]
            
            # 生成带时间戳的文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if output_path is None:
                # 创建统一的运行目录
                run_dir = f"./data/hidden_state/run_{timestamp}/"
                os.makedirs(run_dir, exist_ok=True)
                output_path = f"{run_dir}hidden_state_curves_{self.config.feature_level}.png"
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # 绘制隐藏状态曲线
            plt.figure(figsize=(15, 10))
            
            # 子图1: 总体隐藏状态变化
            plt.subplot(2, 2, 1)
            plt.plot(np.mean(hidden_np, axis=1))
            plt.title("Mean Hidden State Over Time")
            plt.xlabel("Sample Sequence")
            plt.ylabel("Mean Activation")
            plt.grid(True, alpha=0.3)
            
            # 子图2: 变化率热图
            plt.subplot(2, 2, 2)
            change_rates = np.abs(np.diff(hidden_np, axis=0))
            sns.heatmap(change_rates.T, cmap='YlOrRd', cbar=True)
            plt.title("Hidden State Change Rates (Heatmap)")
            plt.xlabel("Sample Sequence")
            plt.ylabel("Hidden Dimension")
            
            # 子图3: 维度活跃度
            plt.subplot(2, 2, 3)
            dimension_means = np.mean(hidden_np, axis=0)
            plt.bar(range(len(dimension_means)), dimension_means)
            plt.title("Dimension Activation Levels")
            plt.xlabel("Hidden Dimension")
            plt.ylabel("Mean Activation")
            plt.grid(True, alpha=0.3)
            
            # 子图4: 变化率分布
            plt.subplot(2, 2, 4)
            plt.hist(change_rates.flatten(), bins=50, alpha=0.7, edgecolor='black')
            plt.title("Change Rate Distribution")
            plt.xlabel("Change Rate")
            plt.ylabel("Frequency")
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Hidden state curves saved to {output_path}")
            
            # 返回生成的文件路径列表
            return [output_path]
            
        except ImportError:
            logger.warning("Matplotlib or seaborn not available for plotting")
            return []
        except Exception as e:
            logger.warning(f"Failed to plot hidden state curves: {e}")
            return []
    
    def save_analysis_report(self, analysis_results: Dict[str, Any], 
                           output_dir: str = "./data/hidden_state/", 
                           run: Optional[int] = None) -> str:
        """保存分析报告"""
        # 创建统一的运行目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_suffix = f"_run{run}" if run is not None else ""
        run_dir = f"{output_dir}run_{timestamp}{run_suffix}/"
        os.makedirs(run_dir, exist_ok=True)
        
        logger.info(f"Saving hidden state analysis report to {run_dir}")
        
        # 防御性检查：analysis_results 可能为 None 或非 dict（会导致 "in" 操作抛出 TypeError）
        if not analysis_results or not isinstance(analysis_results, dict):
            logger.warning(f"No or invalid analysis_results provided to save_analysis_report; received: {type(analysis_results)}. Skipping stats section.")
            analysis_results = {}
        
        # 保存原始隐藏状态数据
        if self.hidden_states:
            # 合并所有隐藏状态
            all_hidden_states = []
            for i, batch_hidden in enumerate(self.hidden_states):
                if batch_hidden.dim() == 3 and batch_hidden.size(0) == 2:  # 双向
                    combined_hidden = torch.cat([batch_hidden[0], batch_hidden[1]], dim=1)
                    all_hidden_states.append(combined_hidden)
                else:
                    all_hidden_states.append(batch_hidden.squeeze(0))
            
            hidden_tensor = torch.cat(all_hidden_states, dim=0)
            hidden_np = hidden_tensor.numpy()
            
            # 保存原始隐藏状态数据
            raw_data_filename = f"{run_dir}hidden_states_raw.csv"
            raw_data = []
            for sample_idx in range(hidden_np.shape[0]):
                for dim_idx in range(hidden_np.shape[1]):
                    raw_data.append({
                        'sample_index': sample_idx,
                        'dimension': f'dim_{dim_idx}',
                        'hidden_value': hidden_np[sample_idx, dim_idx]
                    })
            
            df_raw = pd.DataFrame(raw_data)
            df_raw.to_csv(raw_data_filename, index=False)
            logger.info(f"Raw hidden state data saved to {raw_data_filename}")
        
        # 保存统计报告
        stats_filename = f"{run_dir}hidden_state_analysis.csv"
        
        report_data = []
        
        # 添加基本统计信息
        if "hidden_state_stats" in analysis_results:
            stats = analysis_results["hidden_state_stats"]
            report_data.append({
                'metric': 'hidden_state_mean',
                'value': stats['mean_hidden_state'],
                'description': 'Mean hidden state activation'
            })
            report_data.append({
                'metric': 'hidden_state_std', 
                'value': stats['std_hidden_state'],
                'description': 'Standard deviation of hidden states'
            })
        
        if "change_rate_stats" in analysis_results:
            stats = analysis_results["change_rate_stats"]
            report_data.append({
                'metric': 'change_rate_mean',
                'value': stats['mean_change_rate'],
                'description': 'Mean change rate between samples'
            })
            report_data.append({
                'metric': 'change_rate_std',
                'value': stats['std_change_rate'], 
                'description': 'Standard deviation of change rates'
            })
        
        if "temporal_analysis" in analysis_results:
            temporal = analysis_results["temporal_analysis"]
            report_data.append({
                'metric': 'temporal_volatility',
                'value': temporal['volatility_index'],
                'description': 'Volatility index of temporal changes'
            })
            report_data.append({
                'metric': 'temporal_trend',
                'value': temporal['temporal_change_trend'],
                'description': 'Overall trend of changes over time'
            })
        
        if report_data:
            df = pd.DataFrame(report_data)
            df.to_csv(stats_filename, index=False)
            logger.info(f"Hidden state analysis report saved to {stats_filename}")
        
        return stats_filename


def create_lstm_hidden_analyzer(model: nn.Module) -> LSTMHiddenStateAnalyzer:
    return LSTMHiddenStateAnalyzer(model)