"""
WandB integration for dyslexia-seqmod project
Handles all WandB logging functionality
"""

import wandb
import numpy as np
from typing import Dict, List, Any, Optional
from logger_config import logger


class WandBLogger:
    """WandB日志记录器"""
    _instance = None
    
    def __new__(cls, project_name: str = None, run_name: str = None, config: Dict[str, Any] = None):
        """单例模式实现"""
        if cls._instance is None:
            cls._instance = super(WandBLogger, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, project_name: str = None, run_name: str = None, config: Dict[str, Any] = None):
        """初始化WandB记录器
        
        Args:
            project_name: 项目名称
            run_name: 运行名称
            config: 配置参数
        """
        if not hasattr(self, 'initialized'):
            self.project_name = project_name
            self.run_name = run_name
            self.config = config
            self.initialized = False
            self.enabled = True  # 默认启用wandb
    
    @classmethod
    def get_instance(cls):
        """获取单例实例"""
        if cls._instance is None:
            cls._instance = WandBLogger()
        return cls._instance
    
    def enable(self):
        """启用wandb日志记录"""
        self.enabled = True
    
    def disable(self):
        """禁用wandb日志记录"""
        self.enabled = False
        if self.initialized:
            self.finish()
    
    def is_enabled(self) -> bool:
        """检查wandb是否启用"""
        return self.enabled
    
    def init_wandb(self) -> None:
        """初始化WandB运行"""
        if not self.enabled:
            logger.info("WandB is disabled, skipping initialization")
            return
            
        try:
            wandb.init(
                project=self.project_name,
                name=self.run_name,
                config=self.config
            )
            self.initialized = True
            logger.info(f"WandB initialized successfully for project: {self.project_name}, run: {self.run_name}")
        except Exception as e:
            logger.warning(f"Failed to initialize WandB: {e}")
            self.initialized = False
    
    def log_training_metrics(self, 
                           metrics_dict: Dict[str, Any]) -> None:
        """记录训练指标
        
        Args:
            metrics_dict: 包含训练指标的字典
        """
        if not self.enabled or not self.initialized:
            return
            
        try:
            wandb.log(metrics_dict)
        except Exception as e:
            logger.warning(f"Failed to log training metrics to WandB: {e}")
    
    def log_final_metrics(self, 
                         final_train_loss: float,
                         final_dev_loss: float,
                         final_dev_accuracy: float,
                         total_epochs: int) -> None:
        """记录最终训练指标
        
        Args:
            final_train_loss: 最终训练损失
            final_dev_loss: 最终验证损失
            final_dev_accuracy: 最终验证准确率
            total_epochs: 总训练轮次
        """
        if not self.initialized:
            return
            
        wandb.log({
            'final_train_loss': final_train_loss,
            'final_dev_loss': final_dev_loss,
            'final_dev_accuracy': final_dev_accuracy,
            'total_epochs': total_epochs
        })
    
    def log_fold_results(self, 
                        test_fold: int, 
                        test_accuracy: List[float], 
                        mission: str) -> None:
        """记录每个fold的测试结果
        
        Args:
            test_fold: fold编号
            test_accuracy: 测试准确率列表
            mission: 任务类型（classification或regression）
        """
        if not self.initialized:
            return
            
        if mission == "classification":
            fold_metrics = {
                f"fold_{test_fold}_accuracy": test_accuracy[0],
                f"fold_{test_fold}_precision": test_accuracy[1],
                f"fold_{test_fold}_recall": test_accuracy[2],
                f"fold_{test_fold}_f1": test_accuracy[3]
            }
        else:
            fold_metrics = {
                f"fold_{test_fold}_mse": test_accuracy[0],
                f"fold_{test_fold}_mae": test_accuracy[1],
                f"fold_{test_fold}_r2": test_accuracy[2],
                f"fold_{test_fold}_mape": test_accuracy[3],
                f"fold_{test_fold}_median_ae": test_accuracy[4]
            }
        
        wandb.log(fold_metrics)
    
    def log_final_results(self, 
                         final_scores_mean: np.ndarray,
                         final_scores_std: np.ndarray,
                         mission: str) -> None:
        """记录最终结果
        
        Args:
            final_scores_mean: 最终得分均值
            final_scores_std: 最终得分标准差
            mission: 任务类型（classification或regression）
        """
        if not self.initialized:
            return
            
        if mission == "classification":
            metrics_names = ["auc", "accuracy", "precision", "recall", "f1"]
        else:
            metrics_names = ["mse", "mae", "r2", "mape", "median_ae"]
        
        final_metrics = {}
        for i, metric in enumerate(metrics_names):
            final_metrics[f"final_{metric}"] = final_scores_mean[i]
            final_metrics[f"final_{metric}_std"] = final_scores_std[i]
        
        wandb.log(final_metrics)
    
    def finish(self) -> None:
        """结束WandB运行"""
        if self.initialized:
            wandb.finish()


def create_wandb_config(args, config) -> Dict[str, Any]:
    """创建WandB配置字典
    
    Args:
        args: 命令行参数
        config: 配置对象
        
    Returns:
        WandB配置字典
    """
    # 获取当前模型的默认参数
    model_params = config.default_params.get(args.model, {})
    
    return {
        'model': args.model,
        'wordvectors': args.wordvectors,
        'tune': config.tune,
        'mission': config.mission,
        'smash': args.smash,
        'plot': args.plot,
        'batch_size': model_params.get('batch_size', 16),
        'learning_rate': model_params.get('lr', 0.001),
        'epochs': model_params.get('epochs', 50),
        'hidden_size': model_params.get('lstm_hidden_size', model_params.get('dim', 8)),
        'num_layers': model_params.get('n_layers', 1),
        'dropout': model_params.get('dropout', 0.5)
    }