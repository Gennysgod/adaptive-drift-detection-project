#!/usr/bin/env python3
"""
主控制器 - 用户自定义实验配置
功能：根据用户配置执行实验矩阵
"""

import itertools
import time
from typing import List, Dict

from run_experiment import run_experiment
from configs.base_config import RANDOM_SEEDS, DEFAULT_BASE_CONFIG
from configs.scenarios_config import get_scenario_by_name
from configs.detectors_config import DETECTORS
from configs.learners_config import LEARNERS

# ============================================================================
# 用户自定义配置区域 - 请在此处修改您的实验配置
# ============================================================================

# 配置1: 选择场景（从configs/scenarios_config.py中选择）
USER_SCENARIOS = [
    'scenario1-3'
    # 'quick_test',                    # 快速测试场景
    # 'sea_static_moderate_imbalance', # 中度不平衡场景
    # 'sea_concept_drift',             # 概念漂移场景
]

# 配置2: 选择检测器（从configs/detectors_config.py中选择）
USER_DETECTORS = [
    'NoDetector',                    # 无检测器（基准对照）
    'Standard_DDM',                  # 标准DDM
    'DDM_OCI',                       # DDM-OCI
    # 'Adaptive_Weighted_DDM_0.3',     # 自适应加权DDM (α=0.3)
    # 'Adaptive_Weighted_DDM_0.5',     # 自适应加权DDM (α=0.5)
    # 'Adaptive_Weighted_DDM_0.8',     # 自适应加权DDM (α=0.8)
]

# 配置3: 选择学习器（从configs/learners_config.py中选择）
USER_LEARNERS = [
    'OnlineBagging',                 # 在线装袋分类器
]

# 配置4: 选择随机种子（可以自定义或使用预设的100个种子）
# USER_SEEDS = [42, 123, 456]         # 自定义种子列表
USER_SEEDS = RANDOM_SEEDS          # 使用预设的100个随机种子

# ============================================================================
# 以下代码无需修改
# ============================================================================


def run_experiment_matrix(scenarios: List[Dict], detectors: List[Dict], learners: List[Dict],
                         seeds: List[int] = None, base_config: Dict = None) -> List[str]:
    """
    执行实验矩阵

    Args:
        scenarios: 场景配置列表
        detectors: 检测器配置列表
        learners: 学习器配置列表
        seeds: 随机种子列表
        base_config: 基础配置

    Returns:
        List[str]: 所有结果文件路径
    """
    if seeds is None:
        seeds = RANDOM_SEEDS

    if base_config is None:
        base_config = DEFAULT_BASE_CONFIG.copy()

    # 生成实验矩阵
    experiment_matrix = list(itertools.product(scenarios, detectors, learners, seeds))
    total_experiments = len(experiment_matrix)

    print(f"开始执行实验矩阵:")
    print(f"  场景数: {len(scenarios)}")
    print(f"  检测器数: {len(detectors)}")
    print(f"  学习器数: {len(learners)}")
    print(f"  种子数: {len(seeds)}")
    print(f"  总实验数: {total_experiments}")
    print("=" * 80)

    result_paths = []
    start_time = time.time()

    # 执行所有实验
    for i, (scenario, detector, learner, seed) in enumerate(experiment_matrix, 1):
        print(f"\n[{i}/{total_experiments}] 执行实验:")
        print(f"  场景: {scenario['name']}")
        print(f"  检测器: {detector['name']}")
        print(f"  学习器: {learner['name']}")
        print(f"  种子: {seed}")

        # 设置种子
        scenario_config = scenario['config'].copy()
        scenario_config['seed'] = seed

        # 设置基础配置
        current_base_config = base_config.copy()
        current_base_config['seed'] = seed

        # 执行实验
        try:
            result_path = run_experiment(scenario_config, detector, learner, current_base_config)
            result_paths.append(result_path)

            # 计算进度和预估时间
            elapsed_time = time.time() - start_time
            avg_time_per_exp = elapsed_time / i
            remaining_time = avg_time_per_exp * (total_experiments - i)

            print(f"  ✓ 完成 ({elapsed_time/60:.1f}分钟已用, 预计还需{remaining_time/60:.1f}分钟)")

        except Exception as e:
            print(f"  ✗ 失败: {str(e)}")
            continue

    total_time = time.time() - start_time
    print(f"\n实验矩阵执行完成!")
    print(f"  成功实验数: {len(result_paths)}/{total_experiments}")
    print(f"  总耗时: {total_time/60:.1f}分钟")

    return result_paths


def get_user_configurations():
    """
    根据用户配置获取实验参数

    Returns:
        tuple: (scenarios, detectors, learners, seeds)
    """
    # 获取场景配置
    scenarios = []
    for scenario_name in USER_SCENARIOS:
        try:
            scenario = get_scenario_by_name(scenario_name)
            scenarios.append(scenario)
        except ValueError as e:
            print(f"警告: {e}")

    # 获取检测器配置
    detectors = []
    for detector_name in USER_DETECTORS:
        detector = next((d for d in DETECTORS if d['name'] == detector_name), None)
        if detector:
            detectors.append(detector)
        else:
            print(f"警告: 未找到检测器 '{detector_name}'")

    # 获取学习器配置
    learners = []
    for learner_name in USER_LEARNERS:
        learner = next((l for l in LEARNERS if l['name'] == learner_name), None)
        if learner:
            learners.append(learner)
        else:
            print(f"警告: 未找到学习器 '{learner_name}'")

    # 使用用户指定的种子
    seeds = USER_SEEDS

    return scenarios, detectors, learners, seeds


def main():
    """主函数 - 执行用户自定义实验"""
    print("=" * 80)
    print("自适应漂移检测实验框架")
    print("=" * 80)

    # 获取用户配置
    scenarios, detectors, learners, seeds = get_user_configurations()

    # 验证配置
    if not scenarios:
        print("错误: 没有有效的场景配置")
        return
    if not detectors:
        print("错误: 没有有效的检测器配置")
        return
    if not learners:
        print("错误: 没有有效的学习器配置")
        return
    if not seeds:
        print("错误: 没有有效的随机种子配置")
        return

    # 显示当前配置
    print(f"\n当前实验配置:")
    print(f"  场景: {[s['name'] for s in scenarios]}")
    print(f"  检测器: {[d['name'] for d in detectors]}")
    print(f"  学习器: {[l['name'] for l in learners]}")
    print(f"  随机种子: {seeds}")
    print()

    # 执行实验矩阵
    result_paths = run_experiment_matrix(scenarios, detectors, learners, seeds)

    print(f"\n所有实验完成! 结果文件:")
    for path in result_paths:
        print(f"  {path}")

    print(f"\n下一步: 运行 'python batch_analyze.py' 生成分析报告")


if __name__ == '__main__':
    main()