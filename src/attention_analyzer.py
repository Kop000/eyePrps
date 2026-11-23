"""
注意力机制分析模块
提供注意力权重的提取、分析和统计功能
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, List, Any, Optional
import os
from logger_config import logger
from result_paths import get_run_output_dir
from datetime import datetime


class AttentionAnalyzer:
    """注意力机制分析器"""
    
    def __init__(self, model: nn.Module, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.attention_results = []
        
    def analyze_attention(self, test_dataset, device: str = "cpu") -> Dict[str, Any]:
        """分析模型的注意力权重"""        
        # 运行预测以获取注意力权重
        self.model.predict_probs(test_dataset, device=device, per_subj=True)
        
        # 获取注意力分析
        attention_analysis = self.model.get_attention_analysis(self.feature_names)
        
        if "error" not in attention_analysis:
            logger.info(f"Attention analysis completed. Mean attention: {attention_analysis['attention_summary']['mean_attention']:.4f}")
            
            # 存储结果
            result = {
                'date': datetime.now().strftime("%Y%m%d-%H:%M"),
                'attention_analysis': attention_analysis,
                'all_attention_weights': attention_analysis["attention_weights"],  # 保存所有样本的注意力权重
                'sample_count': attention_analysis["attention_weights"].shape[0]  # 保存样本数量
            }
            self.attention_results.append(result)
            
            return attention_analysis
        else:
            logger.warning(f"Attention analysis failed: {attention_analysis['error']}")
            return attention_analysis
    
    def get_statistical_summary(self) -> Dict[str, Any]:
        """获取注意力权重的统计摘要"""
        if not self.attention_results:
            return {"error": "No attention results available"}
        
        # 收集所有注意力权重
        all_attention_weights = []
        all_word_attention = {}
        
        for result in self.attention_results:
            analysis = result['attention_analysis']
            if "attention_weights" in analysis:
                attention_weights = analysis["attention_weights"]
                
                # 检查注意力权重是否异常（所有值都是1）
                if np.allclose(attention_weights, 1.0):
                    logger.warning("Attention weights are all 1.0 - this may indicate an issue with attention mechanism")
                    # 跳过异常数据
                    continue
                    
                all_attention_weights.append(attention_weights)
            
            if "word_attention" in analysis:
                for feature, score in analysis["word_attention"].items():
                    if feature not in all_word_attention:
                        all_word_attention[feature] = []
                    all_word_attention[feature].append(score)
        
        # 检查是否有有效数据
        if not all_attention_weights:
            return {"error": "No valid attention weights available (all values were 1.0)"}
        
        # 计算统计信息
        stats = {}
        
        if all_attention_weights:
            # 合并所有注意力权重
            combined_weights = np.concatenate(all_attention_weights, axis=0)
            
            # 计算全局统计
            stats["attention_weights_stats"] = {
                "mean": float(np.mean(combined_weights)),
                "std": float(np.std(combined_weights)),
                "min": float(np.min(combined_weights)),
                "max": float(np.max(combined_weights)),
                "median": float(np.median(combined_weights)),
                "q25": float(np.percentile(combined_weights, 25)),
                "q75": float(np.percentile(combined_weights, 75)),
                "total_samples": len(combined_weights)
            }
            
            # 记录统计信息用于调试
            logger.info(f"Attention weights stats - Mean: {stats['attention_weights_stats']['mean']:.4f}, "
                       f"Std: {stats['attention_weights_stats']['std']:.4f}, "
                       f"Range: [{stats['attention_weights_stats']['min']:.4f}, {stats['attention_weights_stats']['max']:.4f}]")
        
        if all_word_attention:
            # 计算每个特征的平均注意力分数
            feature_stats = {}
            for feature, scores in all_word_attention.items():
                feature_stats[feature] = {
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores)),
                    "min": float(np.min(scores)),
                    "max": float(np.max(scores)),
                    "median": float(np.median(scores)),
                    "count": len(scores)
                }
            
            # 按平均注意力分数排序
            sorted_features = sorted(feature_stats.items(), 
                                   key=lambda x: x[1]["mean"], reverse=True)
            
            stats["feature_attention_stats"] = dict(sorted_features)
            stats["top_features"] = [feature for feature, _ in sorted_features[:10]]
            
            # 记录top特征用于调试
            if stats["top_features"]:
                logger.info(f"Top attention features: {stats['top_features'][:5]}")
        
        return stats
    
    def save_analysis_report(self, output_dir: str = None, 
                           run: Optional[int] = None) -> str:
        """保存注意力分析报告"""
        # 创建统一的运行目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_suffix = f"_run{run}" if run is not None else ""
        output_dir = output_dir or get_run_output_dir("attention")
        run_dir = os.path.join(output_dir, f"run_{timestamp}{run_suffix}")
        os.makedirs(run_dir, exist_ok=True)
        
        # 获取统计摘要
        stats = self.get_statistical_summary()
        
        logger.info(f"Saving attention analysis report to {run_dir}")
        
        # 保存所有样本的注意力权重数据
        all_attention_filename = os.path.join(run_dir, "attention_all_samples.csv")
        all_attention_data = []
        
        for result_idx, result in enumerate(self.attention_results):
            if "all_attention_weights" in result:
                attention_weights = result["all_attention_weights"]
                
                # 检查注意力权重是否异常（所有值都是1）
                if np.allclose(attention_weights, 1.0):
                    logger.warning(f"Attention weights for result {result_idx} are all 1.0 - skipping")
                    continue
                
                # 为每个样本的每个注意力权重保存数据
                for sample_idx in range(attention_weights.shape[0]):
                    sample_attention = attention_weights[sample_idx]
                    
                    # 如果是2D注意力矩阵（seq_len x seq_len）
                    if sample_attention.ndim == 2:
                        for i in range(sample_attention.shape[0]):
                            for j in range(sample_attention.shape[1]):
                                all_attention_data.append({
                                    'result_index': result_idx,
                                    'sample_index': sample_idx,
                                    'source_feature': self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}",
                                    'target_feature': self.feature_names[j] if j < len(self.feature_names) else f"feature_{j}",
                                    'attention_weight': sample_attention[i, j],
                                    'date': result['date']
                                })
                    else:
                        # 如果是1D注意力向量
                        for i in range(len(sample_attention)):
                            all_attention_data.append({
                                'result_index': result_idx,
                                'sample_index': sample_idx,
                                'feature': self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}",
                                'attention_weight': sample_attention[i],
                                'date': result['date']
                            })
        
        if all_attention_data:
            df_all = pd.DataFrame(all_attention_data)
            df_all.to_csv(all_attention_filename, index=False)
            logger.info(f"All attention weights saved to {all_attention_filename}")
        else:
            logger.warning("No valid attention weights to save")
        
        # 保存特征注意力统计
        if "feature_attention_stats" in stats:
            filename = os.path.join(run_dir, "attention_statistical_summary.csv")
            
            report_data = []
            for feature, feature_stats in stats["feature_attention_stats"].items():
                report_data.append({
                    'feature': feature,
                    'mean_attention': feature_stats['mean'],
                    'std_attention': feature_stats['std'],
                    'min_attention': feature_stats['min'],
                    'max_attention': feature_stats['max'],
                    'median_attention': feature_stats['median'],
                    'count': feature_stats['count']
                })
            
            df = pd.DataFrame(report_data)
            df.to_csv(filename, index=False)
            logger.info(f"Attention statistical summary saved to {filename}")
            
            # 保存top特征
            if "top_features" in stats:
                top_features_file = os.path.join(run_dir, "top_attention_features.txt")
                with open(top_features_file, 'w') as f:
                    f.write("Top 10 Attention Features:\n")
                    for i, feature in enumerate(stats["top_features"], 1):
                        f.write(f"{i}. {feature}: {stats['feature_attention_stats'][feature]['mean']:.4f}\n")
                logger.info(f"Top attention features saved to {top_features_file}")
        
        return all_attention_filename if all_attention_data else ""
    
    def plot_attention_heatmap(self, output_dir: str = None, max_samples: int = 10):
        """绘制多个注意力热图"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            if not self.attention_results:
                logger.warning("No attention results to plot")
                return
            
            # 创建统一的运行目录
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if output_dir is None:
                output_dir = get_run_output_dir("attention")
            
            run_dir = os.path.join(output_dir, f"run_{timestamp}")
            os.makedirs(run_dir, exist_ok=True)
            
            logger.info(f"Saving attention heatmaps to {run_dir}")
            
            # 为每个结果绘制多个样本的热图
            for result_idx, result in enumerate(self.attention_results):
                if "all_attention_weights" not in result:
                    continue
                
                attention_weights = result["all_attention_weights"]
                
                # 检查注意力权重是否异常
                if np.allclose(attention_weights, 1.0):
                    logger.warning(f"Attention weights for result {result_idx} are all 1.0 - skipping")
                    continue
                
                # 限制绘制的样本数量
                num_samples = min(attention_weights.shape[0], max_samples)
                
                for sample_idx in range(num_samples):
                    sample_attention = attention_weights[sample_idx]
                    
                    # 如果是2D注意力矩阵
                    if sample_attention.ndim == 2:
                        # 创建热图
                        plt.figure(figsize=(12, 10))
                        sns.heatmap(sample_attention, 
                                   cmap='YlOrRd',
                                   xticklabels=self.feature_names[:sample_attention.shape[1]],
                                   yticklabels=self.feature_names[:sample_attention.shape[0]])
                        plt.title(f"Attention Weights Heatmap - Result {result_idx}, Sample {sample_idx}")
                        plt.xlabel("Target Features")
                        plt.ylabel("Source Features")
                        plt.tight_layout()
                        
                        # 保存热图
                        heatmap_path = os.path.join(run_dir, f"attention_heatmap_result{result_idx}_sample{sample_idx}.png")
                        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
                        plt.close()
                        
                        logger.info(f"Attention heatmap saved to {heatmap_path}")
                    
                    # 如果是1D注意力向量
                    elif sample_attention.ndim == 1:
                        # 创建条形图
                        plt.figure(figsize=(15, 8))
                        plt.bar(range(len(sample_attention)), sample_attention)
                        plt.title(f"Attention Weights - Result {result_idx}, Sample {sample_idx}")
                        plt.xlabel("Features")
                        plt.ylabel("Attention Weight")
                        plt.xticks(range(len(sample_attention)), 
                                 self.feature_names[:len(sample_attention)], rotation=45)
                        plt.tight_layout()
                        
                        # 保存条形图
                        bar_path = os.path.join(run_dir, f"attention_barchart_result{result_idx}_sample{sample_idx}.png")
                        plt.savefig(bar_path, dpi=300, bbox_inches='tight')
                        plt.close()
                        
                        logger.info(f"Attention barchart saved to {bar_path}")
            
            # 创建汇总热图（所有样本的平均注意力）
            self._plot_summary_heatmap(run_dir, timestamp)
            
        except ImportError:
            logger.warning("Matplotlib or seaborn not available for plotting")
        except Exception as e:
            logger.warning(f"Failed to plot attention heatmaps: {e}")
    
    def _plot_summary_heatmap(self, output_dir: str, timestamp: str):
        """绘制汇总热图（所有样本的平均注意力）"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # 收集所有有效的注意力权重
            all_attention_weights = []
            
            for result in self.attention_results:
                if "all_attention_weights" in result:
                    attention_weights = result["all_attention_weights"]
                    if not np.allclose(attention_weights, 1.0):
                        all_attention_weights.append(attention_weights)
            
            if not all_attention_weights:
                logger.warning("No valid attention weights for summary heatmap")
                return
            
            # 合并所有注意力权重
            combined_weights = np.concatenate(all_attention_weights, axis=0)
            
            # 计算平均注意力矩阵
            if combined_weights.ndim == 3:  # (samples, seq_len, seq_len)
                mean_attention = combined_weights.mean(axis=0)
                
                plt.figure(figsize=(12, 10))
                sns.heatmap(mean_attention, 
                           cmap='YlOrRd',
                           xticklabels=self.feature_names[:mean_attention.shape[1]],
                           yticklabels=self.feature_names[:mean_attention.shape[0]])
                plt.title("Average Attention Weights Heatmap (All Samples)")
                plt.xlabel("Target Features")
                plt.ylabel("Source Features")
                plt.tight_layout()
                
                summary_path = os.path.join(output_dir, "attention_summary_heatmap.png")
                plt.savefig(summary_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info(f"Summary attention heatmap saved to {summary_path}")
            
            elif combined_weights.ndim == 2:  # (samples, seq_len)
                mean_attention = combined_weights.mean(axis=0)
                
                plt.figure(figsize=(15, 8))
                plt.bar(range(len(mean_attention)), mean_attention)
                plt.title("Average Attention Weights (All Samples)")
                plt.xlabel("Features")
                plt.ylabel("Average Attention Weight")
                plt.xticks(range(len(mean_attention)), 
                         self.feature_names[:len(mean_attention)], rotation=45)
                plt.tight_layout()
                
                summary_path = os.path.join(output_dir, "attention_summary_barchart.png")
                plt.savefig(summary_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info(f"Summary attention barchart saved to {summary_path}")
                
        except Exception as e:
            logger.warning(f"Failed to plot summary heatmap: {e}")


def create_attention_analyzer(model: nn.Module, feature_names: List[str]) -> AttentionAnalyzer:
    """创建注意力分析器实例"""
    return AttentionAnalyzer(model, feature_names)
