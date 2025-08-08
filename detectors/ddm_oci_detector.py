"""
DDM-OCI漂移检测器模块
功能：实现DDM-OCI (Drift Detection Method for Online Class Imbalance) 算法
基于论文 'Concept_drift_detection_for_online_class_imbalance_learning' by Shuo Wang等人
"""

import math
from .ddm_detector import DDM


class DDMOCI(DDM):
    """
    DDM-OCI (Drift Detection Method for Online Class Imbalance) 检测器

    专门针对类不平衡在线学习场景设计的概念漂移检测算法。
    基于时间衰减召回率监控少数类性能变化，使用反转检测逻辑。

    算法特点：
    1. 监控少数类召回率下降而非错误率上升
    2. 使用时间衰减召回率：R_k^(t) = η' * R_k^(t-1) + (1-η') * [x←c_k]
    3. 反转检测逻辑：p_i - s_i ≤ p_max - α*s_max
    4. 冷却期机制：检测到漂移后暂停50个时间步
    """

    def __init__(self, target_class=1, decay_factor=0.9):
        """
        初始化DDM-OCI检测器

        Args:
            target_class: 监控的少数类标签（默认为1）
            decay_factor: 时间衰减因子η'（默认为0.9）
        """
        super().__init__()

        # DDM-OCI特有参数
        self.target_class = target_class
        self.decay_factor = decay_factor

        # 时间衰减召回率
        self.time_decay_recall = 0.0

        # 历史最大值记录（用于反转检测逻辑）
        self.max_level = 0.0        # p_max + s_max的历史最大值
        self.max_recall = 0.0       # 对应的p_max
        self.max_std = 0.0          # 对应的s_max

        # 目标类样本计数
        self.target_samples = 0

        # 冷却期机制
        self.cooling_period = 50    # 冷却期长度
        self.cooling_counter = 0    # 冷却期计数器
        self.in_cooling = False     # 是否处于冷却期

        # 重置父类的统计变量以适应DDM-OCI
        self._reset_statistics()

    def update(self, y_true, y_pred):
        """
        更新DDM-OCI检测器状态

        Args:
            y_true: 真实标签
            y_pred: 预测标签
        """
        # 重置状态标志
        self._drift_detected = False
        self._warning_detected = False

        # 处理冷却期
        if self.in_cooling:
            self.cooling_counter += 1
            if self.cooling_counter >= self.cooling_period:
                self.in_cooling = False
                self.cooling_counter = 0
            return  # 冷却期内不进行检测

        # 只处理目标类（少数类）样本
        if y_true != self.target_class:
            return

        # 更新目标类样本计数
        self.target_samples += 1

        # 计算指示函数值：正确分类少数类样本时为1，否则为0
        indicator = 1.0 if y_true == y_pred else 0.0

        # 更新时间衰减召回率：R_k^(t) = η' * R_k^(t-1) + (1-η') * [x←c_k]
        self.time_decay_recall = (self.decay_factor * self.time_decay_recall +
                                 (1 - self.decay_factor) * indicator)

        # 将时间衰减召回率作为新的p_i
        self.error_rate = self.time_decay_recall

        # 计算标准差：s_i = sqrt(p_i * (1 - p_i) / n)
        if self.target_samples > 1:
            self.std_dev = math.sqrt(
                self.error_rate * (1 - self.error_rate) / self.target_samples
            )
        else:
            self.std_dev = 0.0

        # 更新历史最大值记录（用于反转检测逻辑）
        current_level = self.error_rate + self.std_dev
        if current_level > self.max_level:
            self.max_level = current_level
            self.max_recall = self.error_rate
            self.max_std = self.std_dev

        # DDM-OCI反转检测逻辑（需要足够的样本才开始检测）
        if self.target_samples > 50 and self.max_level > 0:
            current_lower_bound = self.error_rate - self.std_dev

            # 漂移检测：p_i - s_i ≤ p_max - 3*s_max
            drift_threshold = self.max_recall - 3 * self.max_std
            if current_lower_bound <= drift_threshold:
                self._drift_detected = True
                self._start_cooling_period()
                self._reset_statistics()

            # 警告检测：p_i - s_i ≤ p_max - 2*s_max
            elif current_lower_bound <= self.max_recall - 2 * self.max_std:
                self._warning_detected = True

    def _start_cooling_period(self):
        """启动冷却期"""
        self.in_cooling = True
        self.cooling_counter = 0

    def _reset_statistics(self):
        """重置DDM-OCI统计信息"""
        self.target_samples = 0
        self.time_decay_recall = 0.0
        self.error_rate = 0.0
        self.std_dev = 0.0
        self.max_level = 0.0
        self.max_recall = 0.0
        self.max_std = 0.0

    def reset(self):
        """重置检测器到初始状态并启动冷却期"""
        self._reset_statistics()
        self._drift_detected = False
        self._warning_detected = False
        self._start_cooling_period()


class DDMOCIWrapper:
    """
    DDM-OCI 检测器包装类
    提供统一的接口，便于集成到现有实验框架中
    """

    def __init__(self, target_class=1, decay_factor=0.9):
        """
        初始化 DDM-OCI 检测器包装类

        Args:
            target_class: 监控的少数类标签（默认为1）
            decay_factor: 时间衰减因子η'（默认为0.9）
        """
        self.detector = DDMOCI(target_class=target_class, decay_factor=decay_factor)

    def update(self, y_true: int, y_pred: int) -> None:
        """
        更新检测器状态

        Args:
            y_true: 真实标签
            y_pred: 预测标签
        """
        self.detector.update(y_true, y_pred)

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
        重置检测器状态并启动冷却期
        """
        self.detector.reset()

    @property
    def target_class(self) -> int:
        """获取监控的目标类"""
        return self.detector.target_class

    @property
    def time_decay_recall(self) -> float:
        """获取当前时间衰减召回率"""
        return self.detector.time_decay_recall

    @property
    def target_samples_count(self) -> int:
        """获取已处理的目标类样本数量"""
        return self.detector.target_samples

    @property
    def in_cooling_period(self) -> bool:
        """检查是否处于冷却期"""
        return self.detector.in_cooling