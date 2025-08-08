"""
结果评估模块
功能：记录实验过程中每个时间步的关键指标并保存为CSV文件
"""

import csv
import os
from typing import List, Dict, Any


class Evaluator:
    """
    实验结果评估器
    记录实验过程中的关键指标并保存为CSV文件
    """

    def __init__(self, filepath: str):
        """
        初始化评估器

        Args:
            filepath: 结果文件保存路径
        """
        self.filepath = filepath
        self.records: List[Dict[str, Any]] = []

    def record(self, step: int, y_true: int, y_pred: int, drift_flag: bool) -> None:
        """
        记录单个样本的结果

        Args:
            step: 时间步
            y_true: 真实标签
            y_pred: 预测标签
            drift_flag: 是否检测到漂移
        """
        record = {
            'step': step,
            'y_true': y_true,
            'y_pred': y_pred,
            'drift_detected': drift_flag
        }
        self.records.append(record)

    def save(self) -> None:
        """
        将所有记录保存到CSV文件
        """
        # 确保结果目录存在
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

        # 写入CSV文件
        with open(self.filepath, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['step', 'y_true', 'y_pred', 'drift_detected']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            # 写入表头
            writer.writeheader()

            # 写入所有记录
            for record in self.records:
                writer.writerow(record)

        print(f"实验结果已保存到: {self.filepath}")