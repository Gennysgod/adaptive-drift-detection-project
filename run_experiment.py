#!/usr/bin/env python3
"""
实验执行器 - 核心实验运行逻辑
功能：执行单次实验，实现Prequential评估循环
"""

import os
import csv
import importlib
from typing import Dict, Any, Iterator, Tuple
from data.data_generator import create_datastream
from evaluation.metrics import MetricsTracker


def run_experiment(scenario_config: Dict, detector_config: Dict, learner_config: Dict, base_config: Dict) -> str:
    """
    执行单次实验运行

    Args:
        scenario_config: 数据流场景配置（来自data_generator.py的create_datastream配置）
        detector_config: 漂移检测器配置（包括检测器类型和参数）
        learner_config: 在线学习器配置（River学习器参数）
        base_config: 全局基础配置（随机种子、冷却期等）

    Returns:
        str: 保存的结果文件路径
    """
    # 1. 初始化阶段
    print(f"开始实验: {scenario_config['name']} + {detector_config['name']} + {learner_config['name']}")

    # 创建数据流
    datastream = create_datastream(scenario_config)

    # 初始化检测器
    detector = _create_detector(detector_config)

    # 初始化学习器
    learner = _create_learner(learner_config)
    original_learner_config = learner_config  # 保存配置用于重置

    # 初始化指标跟踪器
    metrics_tracker = MetricsTracker()

    # 冷却期控制
    cooling_period = base_config.get('cooling_period', 50)
    cooldown_counter = 0

    # 结果记录
    results = []
    timestep = 0

    # 2. Prequential评估主循环
    for x, y, metadata in datastream:
        timestep += 1

        # 2.1 预测（在看到真实标签前）
        y_pred = learner.predict_one(x)

        # 处理初始预测为None的情况
        if y_pred is None:
            y_pred = 0  # 默认预测为多数类

        # 2.2 更新指标和检测器
        metrics_tracker.update(y, y_pred)

        # 2.3 漂移检测与处理
        drift_detected = False
        if detector is not None:
            detector.update(y, y_pred)
            drift_detected = detector.detected_change()

        in_cooling_period = cooldown_counter > 0

        if drift_detected and not in_cooling_period:
            # 重置学习器和检测器
            learner = _create_learner(original_learner_config)  # 重新创建学习器
            if detector is not None:
                detector.reset()
            # 启动冷却期
            cooldown_counter = cooling_period
            print(f"  漂移检测并重置 @ 时间步 {timestep}")

        # 更新冷却期计数器
        if cooldown_counter > 0:
            cooldown_counter -= 1

        # 2.4 模型学习
        learner.learn_one(x, y)

        # 2.5 记录当前时间步数据
        current_metrics = metrics_tracker.get_current_metrics()
        results.append({
            'timestep': timestep,
            'y_true': y,
            'y_pred': y_pred,
            'minority_recall': current_metrics['minority_recall'],
            'g_mean': current_metrics['g_mean'],
            'prequential_auc': current_metrics['prequential_auc'],
            'is_drift_detected': drift_detected,
            'is_real_drift': metadata['is_real_drift']
        })

        # 进度报告
        if timestep % 1000 == 0:
            print(f"  进度: {timestep} 样本处理完成")

    # 3. 保存结果
    result_path = _save_results(results, scenario_config, detector_config, base_config)
    print(f"实验完成，结果保存至: {result_path}")

    return result_path


def _create_detector(detector_config: Dict) -> Any:
    """创建漂移检测器实例"""
    detector_class = detector_config['class']
    detector_params = detector_config.get('params', {})

    if detector_class is None:
        # 无检测器选项，返回None
        return None
    elif detector_class == 'DDMWrapper':
        from detectors.ddm_detector import DDMWrapper
        return DDMWrapper(**detector_params)
    elif detector_class == 'DDMOCIWrapper':
        from detectors.ddm_oci_detector import DDMOCIWrapper
        return DDMOCIWrapper(**detector_params)
    elif detector_class == 'AdaptiveWeightedDDMWrapper':
        from detectors.ddm_adaptive_detector import AdaptiveWeightedDDMWrapper
        return AdaptiveWeightedDDMWrapper(**detector_params)
    else:
        raise ValueError(f"未知的检测器类型: {detector_class}")


def _create_learner(learner_config: Dict) -> Any:
    """创建在线学习器实例"""
    learner_class = learner_config['class']
    learner_params = learner_config.get('params', {})

    if learner_class == 'models.online_bagging.create_online_bagging_model':
        from models.online_bagging import create_online_bagging_model
        return create_online_bagging_model()
    elif learner_class == 'river.tree.HoeffdingTreeClassifier':
        from river.tree import HoeffdingTreeClassifier
        return HoeffdingTreeClassifier(**learner_params)
    elif learner_class == 'river.naive_bayes.GaussianNB':
        from river.naive_bayes import GaussianNB
        return GaussianNB(**learner_params)
    elif learner_class == 'river.linear_model.LogisticRegression':
        from river.linear_model import LogisticRegression
        return LogisticRegression(**learner_params)
    else:
        raise ValueError(f"未知的学习器类型: {learner_class}")


def _save_results(results: list, scenario_config: Dict, detector_config: Dict, base_config: Dict) -> str:
    """保存实验结果到CSV文件"""
    # 创建结果目录
    results_dir = base_config.get('results_dir', 'results')
    scenario_name = scenario_config['name']
    detector_name = detector_config['name']
    seed = base_config['seed']

    scenario_dir = os.path.join(results_dir, scenario_name)
    detector_dir = os.path.join(scenario_dir, detector_name)
    os.makedirs(detector_dir, exist_ok=True)

    # 保存CSV文件
    result_file = os.path.join(detector_dir, f"run_{seed}.csv")

    with open(result_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['timestep', 'y_true', 'y_pred', 'minority_recall', 'g_mean',
                     'prequential_auc', 'is_drift_detected', 'is_real_drift']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for row in results:
            writer.writerow(row)

    return result_file