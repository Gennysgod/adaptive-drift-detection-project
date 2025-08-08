#!/usr/bin/env python3
"""
检测器配置 - 漂移检测器参数
"""

# 标准检测器配置
DETECTORS = [
    {
        'name': 'NoDetector',
        'class': None,
        'params': {}
    },
    {
        'name': 'Standard_DDM',
        'class': 'DDMWrapper',
        'params': {}
    },
    {
        'name': 'DDM_OCI',
        'class': 'DDMOCIWrapper',
        'params': {}
    },
    {
        'name': 'Adaptive_Weighted_DDM_0',
        'class': 'AdaptiveWeightedDDMWrapper',
        'params': {
            'alpha': 0.0,
            'decay_factor': 0.9,
            'cooling_period': 50
        }
    },
    {
        'name': 'Adaptive_Weighted_DDM_0.3',
        'class': 'AdaptiveWeightedDDMWrapper',
        'params': {
            'alpha': 0.3,
            'decay_factor': 0.9,
            'cooling_period': 50
        }
    },
    {
        'name': 'Adaptive_Weighted_DDM_0.5',
        'class': 'AdaptiveWeightedDDMWrapper',
        'params': {
            'alpha': 0.5,
            'decay_factor': 0.9,
            'cooling_period': 50
        }
    },
    {
        'name': 'Adaptive_Weighted_DDM_0.8',
        'class': 'AdaptiveWeightedDDMWrapper',
        'params': {
            'alpha': 0.8,
            'decay_factor': 0.9,
            'cooling_period': 50
        }
    },
    {
        'name': 'Adaptive_Weighted_DDM_1.0',
        'class': 'AdaptiveWeightedDDMWrapper',
        'params': {
            'alpha': 1.0,
            'decay_factor': 0.9,
            'cooling_period': 50
        }
    }
]

# 默认检测器（用于快速实验）
DEFAULT_DETECTOR = 'Adaptive_Weighted_DDM_0.5'


def get_detector_by_name(detector_name: str) -> dict:
    """
    根据名称获取单个检测器配置

    Args:
        detector_name: 检测器名称

    Returns:
        dict: 检测器配置
    """
    for detector in DETECTORS:
        if detector['name'] == detector_name:
            return detector

    raise ValueError(f"未找到检测器: {detector_name}")


def get_default_detector() -> dict:
    """
    获取默认检测器配置

    Returns:
        dict: 默认检测器配置
    """
    return get_detector_by_name(DEFAULT_DETECTOR)
