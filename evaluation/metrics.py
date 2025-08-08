#!/usr/bin/env python3
"""
指标跟踪器 - 在线评估指标计算
功能：实时计算Prequential AUC、G-mean、少数类召回率等指标
"""

from typing import Dict
import river.metrics


class MetricsTracker:
    """在线指标跟踪器"""
    
    def __init__(self):
        """初始化所有在线指标"""
        # River内置指标
        self.prequential_auc = river.metrics.ROCAUC()
        self.g_mean = river.metrics.GeometricMean()
        
        # 自定义指标计算
        self.tp = 0  # True Positive (少数类正确预测)
        self.fp = 0  # False Positive (多数类错误预测为少数类)
        self.tn = 0  # True Negative (多数类正确预测)
        self.fn = 0  # False Negative (少数类错误预测为多数类)
        
        # 总样本计数
        self.total_samples = 0
    
    def update(self, y_true: int, y_pred: int):
        """
        更新所有指标
        
        Args:
            y_true: 真实标签 (0或1)
            y_pred: 预测标签 (0或1)
        """
        # 更新River内置指标
        self.prequential_auc.update(y_true, y_pred)
        self.g_mean.update(y_true, y_pred)
        
        # 更新混淆矩阵计数
        if y_true == 1 and y_pred == 1:
            self.tp += 1
        elif y_true == 0 and y_pred == 1:
            self.fp += 1
        elif y_true == 0 and y_pred == 0:
            self.tn += 1
        elif y_true == 1 and y_pred == 0:
            self.fn += 1
        
        self.total_samples += 1
    
    def get_current_metrics(self) -> Dict[str, float]:
        """
        获取当前所有指标值
        
        Returns:
            Dict[str, float]: 包含所有指标的字典
        """
        return {
            'prequential_auc': self.prequential_auc.get(),
            'g_mean': self.g_mean.get(),
            'minority_recall': self._calculate_minority_recall(),
            'minority_precision': self._calculate_minority_precision(),
            'majority_recall': self._calculate_majority_recall(),
            'accuracy': self._calculate_accuracy()
        }
    
    def _calculate_minority_recall(self) -> float:
        """
        计算少数类召回率 (Sensitivity)
        
        Returns:
            float: 少数类召回率 = TP / (TP + FN)
        """
        if (self.tp + self.fn) == 0:
            return 0.0
        return self.tp / (self.tp + self.fn)
    
    def _calculate_minority_precision(self) -> float:
        """
        计算少数类精确率
        
        Returns:
            float: 少数类精确率 = TP / (TP + FP)
        """
        if (self.tp + self.fp) == 0:
            return 0.0
        return self.tp / (self.tp + self.fp)
    
    def _calculate_majority_recall(self) -> float:
        """
        计算多数类召回率 (Specificity)
        
        Returns:
            float: 多数类召回率 = TN / (TN + FP)
        """
        if (self.tn + self.fp) == 0:
            return 0.0
        return self.tn / (self.tn + self.fp)
    
    def _calculate_accuracy(self) -> float:
        """
        计算总体准确率
        
        Returns:
            float: 准确率 = (TP + TN) / (TP + TN + FP + FN)
        """
        if self.total_samples == 0:
            return 0.0
        return (self.tp + self.tn) / self.total_samples
    
    def reset(self):
        """重置所有指标"""
        self.prequential_auc = river.metrics.ROCAUC()
        self.g_mean = river.metrics.GeometricMean()
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0
        self.total_samples = 0
    
    def get_confusion_matrix(self) -> Dict[str, int]:
        """
        获取混淆矩阵
        
        Returns:
            Dict[str, int]: 混淆矩阵各项计数
        """
        return {
            'tp': self.tp,
            'fp': self.fp,
            'tn': self.tn,
            'fn': self.fn
        }
    
    def print_summary(self):
        """打印当前指标摘要"""
        metrics = self.get_current_metrics()
        confusion = self.get_confusion_matrix()
        
        print("当前指标摘要:")
        print(f"  Prequential AUC: {metrics['prequential_auc']:.4f}")
        print(f"  G-mean: {metrics['g_mean']:.4f}")
        print(f"  少数类召回率: {metrics['minority_recall']:.4f}")
        print(f"  少数类精确率: {metrics['minority_precision']:.4f}")
        print(f"  多数类召回率: {metrics['majority_recall']:.4f}")
        print(f"  总体准确率: {metrics['accuracy']:.4f}")
        print(f"  混淆矩阵: TP={confusion['tp']}, FP={confusion['fp']}, TN={confusion['tn']}, FN={confusion['fn']}")
        print(f"  总样本数: {self.total_samples}")


if __name__ == '__main__':
    # 简单测试
    tracker = MetricsTracker()
    
    # 模拟一些预测结果
    test_data = [
        (1, 1),  # TP
        (0, 0),  # TN
        (1, 0),  # FN
        (0, 1),  # FP
        (1, 1),  # TP
        (0, 0),  # TN
    ]
    
    for y_true, y_pred in test_data:
        tracker.update(y_true, y_pred)
    
    tracker.print_summary()
