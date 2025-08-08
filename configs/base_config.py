#!/usr/bin/env python3
"""
基础配置 - 全局实验参数
"""
import random
# 标准实验配置：100个随机种子
random.seed(42)
RANDOM_SEEDS = [_ for _ in random.sample(range(101), 10)]
# 快速测试配置（可选）
# RANDOM_SEEDS = [86, 13, 28, 31, 35, 3, 14, 81, 42, 17]

# 漂移检测冷却期（避免连续误报）
DRIFT_COOLING_PERIOD = 50

# 结果保存目录
RESULTS_DIR = "results"

# 实验进度报告间隔
PROGRESS_INTERVAL = 1000

# 默认实验配置
DEFAULT_BASE_CONFIG = {
    'cooling_period': DRIFT_COOLING_PERIOD,
    'results_dir': RESULTS_DIR,
    'progress_interval': PROGRESS_INTERVAL
}
