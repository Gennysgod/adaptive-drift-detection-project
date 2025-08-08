#!/usr/bin/env python3
"""
实验场景配置 - 数据流生成参数（简化版）
"""
import random
# 基础实验场景配置
SCENARIOS = [
    {
        'name': 'sea_static_moderate_imbalance',
        'config': {
            'name': 'sea_static_moderate_imbalance',
            'seed': None,  # 将由main.py动态设置
            'total_samples': 10000,
            'base_generator': 'SEA',
            'imbalance_schedule': [{'change_point': 1, 'imbalance_ratio': 1/9}]
        }
    },
    {
        'name': 'sea_concept_drift',
        'config': {
            'name': 'sea_concept_drift',
            'seed': None,
            'total_samples': 15000,
            'base_generator': 'SEA',
            'drift_schedule': [
                {'drift_point': 0, 'concept': 0},     # 初始概念
                {'drift_point': 5001, 'concept': 1},
                {'drift_point': 10001, 'concept': 2}
            ],
            'imbalance_schedule': [{'change_point': 1, 'imbalance_ratio': 1/9}]
        }
    },
    {
        'name': 'quick_test',
        'config': {
            'name': 'quick_test',
            'seed': None,
            'total_samples': 2000,
            'base_generator': 'SEA',
            'drift_schedule': [
                {'drift_point': 0, 'concept': 0},     # 初始概念
                {'drift_point': 1001, 'concept': 1}
            ],
            'imbalance_schedule': [{'change_point': 1, 'imbalance_ratio': 1/9}]
        }
    },
    {
        'name': 'scenario1-3',
        'config': {
            'name': 'scenario1-3',
            'seed': None,
            'total_samples': 1000,
            'base_generator': 'SEA',
            'drift_schedule': [
                {'drift_point': 0, 'concept': 3},     # 初始概念
                {'drift_point': 501, 'concept': 1}
            ],
            'imbalance_schedule': [{'change_point': 1, 'imbalance_ratio': 0.08}]
        }
    }
]

def get_scenario_by_name(scenario_name: str) -> dict:
    """
    根据名称获取单个场景配置

    Args:
        scenario_name: 场景名称

    Returns:
        dict: 场景配置
    """
    for scenario in SCENARIOS:
        if scenario['name'] == scenario_name:
            return scenario

    raise ValueError(f"未找到场景: {scenario_name}")
