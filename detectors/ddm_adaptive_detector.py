"""
Adaptive-Weighted-DDM漂移检测器模块
功能：实现Adaptive-Weighted-DDM算法，对DDM-OCI的扩展
引入可配置的少数类加权性能指标，提供更灵活的业务场景适应能力
"""

import math
from .ddm_detector import DDM


class AdaptiveWeightedDDM(DDM):
    """
    Adaptive-Weighted-DDM检测器

    基于DDM-OCI的扩展算法，使用可配置的加权性能指标监控概念漂移。
    将单一召回率监控扩展为精确率和召回率的加权组合。

    算法特点：
    1. 加权性能指标：Wc(t) = α × Pc(t) + (1-α) × Rc(t)
    2. 时间衰减计数器：维护TP、FP、FN的时间衰减统计
    3. 反转检测逻辑：监控性能下降而非错误率上升
    4. 冷却期机制：检测到漂移后暂停指定时间步数
    """

    def __init__(self, target_class=1, alpha=0.5, decay_factor=0.9, cooling_period=50):
        """
        初始化Adaptive-Weighted-DDM检测器

        Args:
            target_class: 监控的少数类标签（默认为1）
            alpha: 权重系数，控制精确率与召回率的权衡，范围[0,1]（默认为0.5）
            decay_factor: 时间衰减因子η'（默认为0.9）
            cooling_period: 冷却期长度（默认为50）
        """
        super().__init__()

        # Adaptive-Weighted-DDM特有参数
        self.target_class = target_class
        self.alpha = alpha  # 权重系数：α × Precision + (1-α) × Recall
        self.decay_factor = decay_factor
        self.cooling_period = cooling_period

        # 时间衰减计数器
        self.td_tp = 0.0  # 时间衰减真正例
        self.td_fp = 0.0  # 时间衰减假正例
        self.td_fn = 0.0  # 时间衰减假负例
    
        # 当前性能指标
        self.precision = 0.0
        self.recall = 0.0
        self.weighted_performance = 0.0

        # 历史最大值记录（用于反转检测逻辑）
        self.p_max = 0.0  # 历史最大加权性能
        self.s_max = 0.0  # 对应的标准差

        # 目标类样本计数
        self.target_samples = 0

        # 冷却期机制
        self.cooldown_counter = 0

        # 重置父类统计变量
        self._reset_statistics()

    def update(self, y_true, y_pred):
        """
        更新Adaptive-Weighted-DDM检测器状态

        Args:
            y_true: 真实标签
            y_pred: 预测标签
        """
        # 重置状态标志
        self._drift_detected = False
        self._warning_detected = False

        # 处理冷却期
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return  # 冷却期内不进行检测

        # 衰减历史计数器
        self.td_tp *= self.decay_factor
        self.td_fp *= self.decay_factor
        self.td_fn *= self.decay_factor

        # 更新当前计数器
        decay_complement = 1 - self.decay_factor

        if y_true == self.target_class and y_pred == self.target_class:
            # 真正例 (TP)
            self.td_tp += decay_complement
            self.target_samples += 1
        elif y_true != self.target_class and y_pred == self.target_class:
            # 假正例 (FP)
            self.td_fp += decay_complement
        elif y_true == self.target_class and y_pred != self.target_class:
            # 假负例 (FN)
            self.td_fn += decay_complement
            self.target_samples += 1
        # 真负例 (TN) 不需要处理，因为不涉及目标类

        # 计算性能指标
        self._calculate_performance_metrics()

        # 将加权性能作为新的p_i
        self.error_rate = self.weighted_performance

        # 计算标准差
        if self.target_samples > 1:
            self.std_dev = math.sqrt(
                self.error_rate * (1 - self.error_rate) / self.target_samples
            )
        else:
            self.std_dev = 0.0

        # 更新历史最大值记录
        current_level = self.error_rate + self.std_dev
        if current_level > self.p_max + self.s_max:
            self.p_max = self.error_rate
            self.s_max = self.std_dev

        # 反转检测逻辑（需要足够的样本才开始检测）
        if self.target_samples > 30 and self.p_max > 0:
            current_lower_bound = self.error_rate - self.std_dev

            # 漂移检测：p_i - s_i ≤ p_max - 3*s_max
            drift_threshold = self.p_max - 3 * self.s_max
            if current_lower_bound <= drift_threshold:
                self._drift_detected = True
                self._start_cooldown()
                self._reset_statistics()

            # 警告检测：p_i - s_i ≤ p_max - 2*s_max
            elif current_lower_bound <= self.p_max - 2 * self.s_max:
                self._warning_detected = True

    def _calculate_performance_metrics(self):
        """计算精确率、召回率和加权性能指标"""
        # 计算精确率：P = TP / (TP + FP)
        if self.td_tp + self.td_fp > 0:
            self.precision = self.td_tp / (self.td_tp + self.td_fp)
        else:
            self.precision = 0.0

        # 计算召回率：R = TP / (TP + FN)
        if self.td_tp + self.td_fn > 0:
            self.recall = self.td_tp / (self.td_tp + self.td_fn)
        else:
            self.recall = 0.0

        # 计算加权性能：W = α × P + (1-α) × R
        self.weighted_performance = (self.alpha * self.precision +
                                   (1 - self.alpha) * self.recall)

    def _start_cooldown(self):
        """启动冷却期"""
        self.cooldown_counter = self.cooling_period

    def _reset_statistics(self):
        """重置Adaptive-Weighted-DDM统计信息"""
        self.target_samples = 0
        self.td_tp = 0.0
        self.td_fp = 0.0
        self.td_fn = 0.0
        self.precision = 0.0
        self.recall = 0.0
        self.weighted_performance = 0.0
        self.error_rate = 0.0
        self.std_dev = 0.0
        self.p_max = 0.0
        self.s_max = 0.0

    def reset(self):
        """重置检测器到初始状态并启动冷却期"""
        self._reset_statistics()
        self._drift_detected = False
        self._warning_detected = False
        self._start_cooldown()


class AdaptiveWeightedDDMWrapper:
    """
    Adaptive-Weighted-DDM 检测器包装类
    提供统一的接口，便于集成到现有实验框架中
    """

    def __init__(self, target_class=1, alpha=0.5, decay_factor=0.9, cooling_period=50):
        """
        初始化 Adaptive-Weighted-DDM 检测器包装类

        Args:
            target_class: 监控的少数类标签（默认为1）
            alpha: 权重系数，控制精确率与召回率的权衡（默认为0.5）
            decay_factor: 时间衰减因子η'（默认为0.9）
            cooling_period: 冷却期长度（默认为50）
        """
        self.detector = AdaptiveWeightedDDM(
            target_class=target_class,
            alpha=alpha,
            decay_factor=decay_factor,
            cooling_period=cooling_period
        )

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
    def alpha(self) -> float:
        """获取权重系数"""
        return self.detector.alpha

    @property
    def weighted_performance(self) -> float:
        """获取当前加权性能分数"""
        return self.detector.weighted_performance

    @property
    def precision(self) -> float:
        """获取当前精确率"""
        return self.detector.precision

    @property
    def recall(self) -> float:
        """获取当前召回率"""
        return self.detector.recall

    @property
    def target_samples_count(self) -> int:
        """获取已处理的目标类样本数量"""
        return self.detector.target_samples

    @property
    def in_cooling_period(self) -> bool:
        """检查是否处于冷却期"""
        return self.detector.cooldown_counter > 0

    @property
    def time_decay_counters(self) -> dict:
        """获取时间衰减计数器状态"""
        return {
            'td_tp': self.detector.td_tp,
            'td_fp': self.detector.td_fp,
            'td_fn': self.detector.td_fn
        }