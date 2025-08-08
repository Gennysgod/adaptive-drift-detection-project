#!/usr/bin/env python3
"""
学习器配置 - 在线学习算法参数（简化版）
"""

# 简化的学习器配置
LEARNERS = [
    {
        'name': 'OnlineBagging',
        'class': 'models.online_bagging.create_online_bagging_model',
        'params': {}
    }
]

# 默认学习器
DEFAULT_LEARNER = 'OnlineBagging'


def get_learner_by_name(learner_name: str) -> dict:
    """
    根据名称获取单个学习器配置

    Args:
        learner_name: 学习器名称

    Returns:
        dict: 学习器配置
    """
    for learner in LEARNERS:
        if learner['name'] == learner_name:
            return learner

    raise ValueError(f"未找到学习器: {learner_name}")


def get_default_learner() -> dict:
    """
    获取默认学习器配置

    Returns:
        dict: 默认学习器配置
    """
    return get_learner_by_name(DEFAULT_LEARNER)
