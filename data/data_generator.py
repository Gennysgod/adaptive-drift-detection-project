"""
数据生成模块 - 重构版本
功能：支持概念漂移和类不平衡的数据流生成，解决类别定义和控制策略问题
"""

from typing import Iterator, Tuple, Dict, Any
import numpy as np
# 使用自定义生成器替代River库
from .sea_generator import CustomSEA
from .stagger_generator import CustomSTAGGER


def validate_config(config: Dict[str, Any]) -> None:
    """
    验证配置字典的有效性
    
    Args:
        config: 数据流配置字典
        
    Raises:
        ValueError: 配置无效时抛出异常
    """
    required_keys = ['name', 'seed', 'total_samples', 'base_generator']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"配置缺少必需的键: {key}")
    
    if config['total_samples'] <= 0:
        raise ValueError("total_samples必须大于0")
    
    if config['base_generator'] not in ['SEA', 'STAGGER']:
        raise ValueError("base_generator必须是'SEA'或'STAGGER'")
    
    # 验证漂移时间表
    if 'drift_schedule' in config:
        for drift in config['drift_schedule']:
            if 'drift_point' not in drift or 'concept' not in drift:
                raise ValueError("drift_schedule中的每个项目必须包含drift_point和concept")
            if drift['drift_point'] < 0 or drift['drift_point'] > config['total_samples']:
                raise ValueError(f"drift_point {drift['drift_point']} 超出有效范围")
    
    # 验证不平衡时间表
    if 'imbalance_schedule' in config:
        for imbalance in config['imbalance_schedule']:
            if 'change_point' not in imbalance or 'imbalance_ratio' not in imbalance:
                raise ValueError("imbalance_schedule中的每个项目必须包含change_point和imbalance_ratio")
            if imbalance['change_point'] <= 0 or imbalance['change_point'] > config['total_samples']:
                raise ValueError(f"change_point {imbalance['change_point']} 超出有效范围")
            if imbalance['imbalance_ratio'] <= 0:
                raise ValueError("imbalance_ratio必须大于0")


def calculate_acceptance_probability(current_imbalance_ratio: float, y_label: int) -> float:
    """
    计算样本接受概率（动态拒绝采样策略）

    动态采样逻辑：
    - 输入IR = class1样本数 : class0样本数的目标比例
    - 当 IR < 1 时：class1为目标少数类，以IR概率接受class1，class0全部接受
    - 当 IR > 1 时：class0为目标少数类，以(1/IR)概率接受class0，class1全部接受
    - 当 IR = 1 时：两类样本都全部接受（平衡情况）

    Args:
        current_imbalance_ratio: 目标不平衡比例 (class1:class0)
        y_label: 样本标签 (0或1)

    Returns:
        float: 接受概率 (0.0-1.0)
    """
    # 输入验证：确保IR为正数
    if current_imbalance_ratio <= 0:
        return 1.0  # 异常情况下默认接受所有样本

    # 数值安全：添加极值保护，防止数值不稳定
    if current_imbalance_ratio < 1e-6:
        current_imbalance_ratio = 1e-6
    if current_imbalance_ratio > 1e6:
        current_imbalance_ratio = 1e6

    # 平衡情况：使用容差比较处理浮点数相等判断
    if abs(current_imbalance_ratio - 1.0) < 1e-9:
        return 1.0  # 平衡情况，两类样本都全部接受

    # 动态采样逻辑
    if current_imbalance_ratio < 1.0:
        # IR < 1: class1为目标少数类
        return current_imbalance_ratio if y_label == 1 else 1.0
    else:
        # IR > 1: class0为目标少数类
        return min(1.0, 1.0 / current_imbalance_ratio) if y_label == 0 else 1.0


def create_datastream(config: Dict[str, Any]) -> Iterator[Tuple[Dict, int, Dict]]:
    """
    根据配置字典创建复杂的数据流生成器 - 智能控制策略版本
    
    Args:
        config: 数据流配置字典
        
    Yields:
        Tuple[Dict, int, Dict]: (特征字典, 标签, 元数据字典)
        
    Raises:
        ValueError: 配置无效时抛出异常
    """
    # 验证配置
    validate_config(config)
    
    # 初始化随机数生成器
    rng = np.random.Generator(np.random.PCG64(config['seed']))
    
    # 初始化计数器和状态
    yielded_sample_count = 0
    
    # 初始化概念漂移状态
    drift_schedule = config.get('drift_schedule', [])
    drift_schedule = sorted(drift_schedule, key=lambda x: x['drift_point'])

    # 确定初始概念：查找drift_point=0的配置，如果没有则使用默认值
    current_concept = 0  # 默认概念
    for drift in drift_schedule:
        if drift['drift_point'] == 0:
            current_concept = drift['concept']
            break

    drift_index = 0
    
    # 初始化类不平衡状态
    imbalance_schedule = config.get('imbalance_schedule', [])
    imbalance_schedule = sorted(imbalance_schedule, key=lambda x: x['change_point'])
    current_imbalance_ratio = 1.0
    imbalance_index = 0
    
    # 创建基础生成器
    if config['base_generator'] == 'SEA':
        base_generator = CustomSEA(variant=current_concept, seed=config['seed'])
    elif config['base_generator'] == 'STAGGER':
        base_generator = CustomSTAGGER(classification_function=current_concept, seed=config['seed'])
    else:
        raise ValueError(f"不支持的生成器类型: {config['base_generator']}")
    
    base_iter = iter(base_generator)

    # 初始化随机数生成器用于拒绝采样
    rng = np.random.Generator(np.random.PCG64(config['seed']))
    
    # 生成样本直到达到目标数量
    while yielded_sample_count < config['total_samples']:
        current_position = yielded_sample_count + 1

        # 检查概念漂移
        is_real_drift = False
        while (drift_index < len(drift_schedule) and
               current_position >= drift_schedule[drift_index]['drift_point']):
            new_concept = drift_schedule[drift_index]['concept']
            if new_concept != current_concept:
                current_concept = new_concept
                is_real_drift = True

                # 重新创建生成器以应用新概念
                if config['base_generator'] == 'SEA':
                    base_generator = CustomSEA(variant=current_concept, seed=config['seed'] + current_position)
                elif config['base_generator'] == 'STAGGER':
                    base_generator = CustomSTAGGER(classification_function=current_concept,
                                           seed=config['seed'] + current_position)
                base_iter = iter(base_generator)

            drift_index += 1

        # 检查类不平衡变化
        while (imbalance_index < len(imbalance_schedule) and
               current_position >= imbalance_schedule[imbalance_index]['change_point']):
            current_imbalance_ratio = imbalance_schedule[imbalance_index]['imbalance_ratio']
            imbalance_index += 1
        
        # 生成原始样本
        x, y = next(base_iter)
        y_int = int(y)

        # 简单拒绝采样策略
        acceptance_prob = calculate_acceptance_probability(current_imbalance_ratio, y_int)
        accept_sample = rng.random() < acceptance_prob

        if accept_sample:
            # 构建元数据
            metadata = {
                'is_real_drift': is_real_drift,
                'imbalance_ratio': current_imbalance_ratio,
                'current_concept': current_concept,
                'sample_position': current_position
            }

            yielded_sample_count += 1
            yield x, y_int, metadata


def evaluate_distribution_quality(samples, target_ir: float) -> Dict[str, float]:
    """
    评估数据流分布质量

    Args:
        samples: 生成的样本列表 [(x, y, metadata), ...]
        target_ir: 目标不平衡比率

    Returns:
        Dict[str, float]: 分布质量指标
    """
    if not samples:
        return {}

    # 提取标签
    labels = [sample[1] for sample in samples]
    total_samples = len(labels)
    minority_count = labels.count(1)
    majority_count = labels.count(0)

    # 计算精度指标
    actual_ir = minority_count / majority_count if majority_count > 0 else float('inf')
    relative_error = abs(actual_ir - target_ir) / target_ir * 100 if target_ir > 0 else 0



    # 计算类别比例
    minority_ratio = minority_count / total_samples if total_samples > 0 else 0
    majority_ratio = majority_count / total_samples if total_samples > 0 else 0

    return {
        'total_samples': total_samples,
        'minority_count': minority_count,
        'majority_count': majority_count,
        'minority_ratio': minority_ratio,
        'majority_ratio': majority_ratio,
        'target_ir': target_ir,
        'actual_ir': actual_ir,
        'relative_error_percent': relative_error,
        'quality_assessment': 'Good' if relative_error < 20 else 'Poor'
    }
