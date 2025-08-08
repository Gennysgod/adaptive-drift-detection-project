"""
DDM漂移检测器模块
功能：实现经典的DDM (Drift Detection Method) 算法，符合River生态系统
"""

import math
from river.base import DriftDetector


class DDM(DriftDetector):
    """
    DDM (Drift Detection Method) 检测器

    基于分类器错误率的统计变化检测概念漂移。
    将每次预测视为伯努利试验，监控错误率及其标准差的变化。

    算法原理：
    1. 错误率：p_i = 错误次数 / 总预测次数
    2. 标准差：s_i = sqrt(p_i * (1 - p_i) / i)
    3. 警告阈值：p_i + s_i >= p_min + 2 * s_min
    4. 漂移阈值：p_i + s_i >= p_min + 3 * s_min
    """

    def __init__(self):
        """初始化DDM检测器"""
        super().__init__()

        # 统计变量
        self.n_samples = 0          # 总样本数
        self.n_errors = 0           # 错误次数
        self.error_rate = 0.0       # 当前错误率
        self.std_dev = 0.0          # 当前标准差

        # 历史最佳记录
        self.min_error_rate = float('inf')  # 历史最低错误率
        self.min_std_dev = float('inf')     # 对应的标准差

        # 状态标志
        self._drift_detected = False
        self._warning_detected = False

    def update(self, error_rate: float) -> None:
        """
        更新检测器状态

        Args:
            error_rate: 错误标志，1表示错误，0表示正确
        """
        # 重置状态标志
        self._drift_detected = False
        self._warning_detected = False

        # 更新统计信息
        self.n_samples += 1
        if error_rate > 0:
            self.n_errors += 1

        # 计算当前错误率和标准差
        if self.n_samples > 0:
            self.error_rate = self.n_errors / self.n_samples
            if self.n_samples > 1:
                self.std_dev = math.sqrt(
                    self.error_rate * (1 - self.error_rate) / self.n_samples
                )
            else:
                self.std_dev = 0.0

        # 更新历史最佳记录
        if self.error_rate + self.std_dev < self.min_error_rate + self.min_std_dev:
            self.min_error_rate = self.error_rate
            self.min_std_dev = self.std_dev

        # 检测漂移和警告
        if self.n_samples > 50:  # 需要足够的样本才开始检测
            current_level = self.error_rate + self.std_dev
            min_level = self.min_error_rate + self.min_std_dev

            # 特殊处理：当历史最佳错误率为0时，使用当前标准差作为基准
            if self.min_error_rate == 0.0 and self.min_std_dev == 0.0:
                threshold_base = 0.0
                warning_threshold = 2 * self.std_dev
                drift_threshold = 3 * self.std_dev
            else:
                threshold_base = min_level
                warning_threshold = threshold_base + 2 * self.min_std_dev
                drift_threshold = threshold_base + 3 * self.min_std_dev

            # 漂移检测：当前水平超过漂移阈值
            if current_level >= drift_threshold:
                self._drift_detected = True
                self._reset_statistics()

            # 警告检测：当前水平超过警告阈值
            elif current_level >= warning_threshold:
                self._warning_detected = True

    def _reset_statistics(self) -> None:
        """重置统计信息"""
        self.n_samples = 0
        self.n_errors = 0
        self.error_rate = 0.0
        self.std_dev = 0.0
        self.min_error_rate = float('inf')
        self.min_std_dev = float('inf')

    @property
    def drift_detected(self) -> bool:
        """是否检测到漂移"""
        return self._drift_detected

    @property
    def warning_detected(self) -> bool:
        """是否处于警告状态"""
        return self._warning_detected

    def reset(self) -> None:
        """重置检测器到初始状态"""
        self._reset_statistics()
        self._drift_detected = False
        self._warning_detected = False


class DDMWrapper:
    """
    DDM 检测器包装类
    提供统一的接口，便于后续扩展其他漂移检测算法
    """

    def __init__(self):
        """初始化 DDM 检测器"""
        self.detector = DDM()

    def update(self, y_true: int, y_pred: int) -> None:
        """
        更新检测器状态

        Args:
            y_true: 真实标签
            y_pred: 预测标签
        """
        # 计算预测错误（1表示错误，0表示正确）
        error = 1.0 if y_true != y_pred else 0.0
        self.detector.update(error)

    def detected_change(self) -> bool:
        """
        检查是否检测到概念漂移

        Returns:
            bool: True 表示检测到漂移，False 表示未检测到
        """
        return self.detector.drift_detected

    def detected_warning(self) -> bool:
        """
        检查是否处于警告状态

        Returns:
            bool: True 表示处于警告状态，False 表示正常
        """
        return self.detector.warning_detected

    def reset(self) -> None:
        """
        重置检测器状态
        为后续扩展做准备
        """
        self.detector.reset()