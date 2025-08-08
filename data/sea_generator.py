"""
自定义SEA数据生成器
基于River库的SEA实现，但允许自定义决策边界参数
"""

import random
from typing import Iterator, Tuple, Dict


class CustomSEA:
    """
    自定义SEA数据生成器
    
    参照River库的SEA实现，但允许自定义决策边界阈值
    原始River SEA的决策边界：
    - variant 0: threshold = 8
    - variant 1: threshold = 9  
    - variant 2: threshold = 7
    """
    
    def __init__(self, variant: int = 0, noise: float = 0.0, seed: int = None):
        """
        初始化SEA生成器
        
        Args:
            variant: 概念变体 (0, 1, 2)，对应不同的决策边界阈值
            noise: 噪声水平 (0.0-1.0)
            seed: 随机种子
        """
        self.variant = variant
        self.noise = noise
        self.seed = seed
        
        # 定义决策边界阈值（可自定义）
        self.thresholds = {
            0: 5.0,  # 原始River SEA variant 0
            1: 7.0,  # 原始River SEA variant 1  
            2: 10.0,  # 原始River SEA variant 2
            # 可以添加更多自定义阈值
            3: 13.0,
            4: 8.0,
            5: 9.0
        }
        
        if variant not in self.thresholds:
            raise ValueError(f"不支持的variant: {variant}，支持的值: {list(self.thresholds.keys())}")
        
        self.threshold = self.thresholds[variant]
        
        # 初始化随机数生成器
        if seed is not None:
            random.seed(seed)
    
    def __iter__(self) -> Iterator[Tuple[Dict[str, float], int]]:
        """返回迭代器"""
        return self
    
    def __next__(self) -> Tuple[Dict[str, float], int]:
        """
        生成下一个样本
        
        Returns:
            Tuple[Dict[str, float], int]: (特征字典, 标签)
        """
        # 生成三个特征，范围[0, 10]
        x1 = random.uniform(0, 10)
        x2 = random.uniform(0, 10)
        x3 = random.uniform(0, 10)
        
        # SEA决策规则：如果 x1 + x2 <= threshold，则y=0，否则y=1
        if x1 + x2 <= self.threshold:
            y = 0
        else:
            y = 1
        
        # 添加噪声
        if self.noise > 0 and random.random() < self.noise:
            y = 1 - y  # 翻转标签
        
        # 构建特征字典（与River格式兼容）
        features = {
            'x1': x1,
            'x2': x2, 
            'x3': x3
        }
        
        return features, y
    
    def take(self, n: int) -> list:
        """
        生成n个样本
        
        Args:
            n: 样本数量
            
        Returns:
            list: 样本列表
        """
        samples = []
        for _ in range(n):
            samples.append(next(self))
        return samples


def get_sea_class_distribution(variant: int, n_samples: int = 10000) -> Dict[str, float]:
    """
    分析SEA生成器的类别分布
    
    Args:
        variant: SEA变体
        n_samples: 分析样本数
        
    Returns:
        Dict[str, float]: 类别分布统计
    """
    generator = CustomSEA(variant=variant, seed=42)
    samples = generator.take(n_samples)
    
    labels = [sample[1] for sample in samples]
    class_0_count = labels.count(0)
    class_1_count = labels.count(1)
    
    return {
        'variant': variant,
        'threshold': generator.threshold,
        'total_samples': n_samples,
        'class_0_count': class_0_count,
        'class_1_count': class_1_count,
        'class_0_ratio': class_0_count / n_samples,
        'class_1_ratio': class_1_count / n_samples,
        'imbalance_ratio': class_1_count / class_0_count if class_0_count > 0 else float('inf')
    }


if __name__ == "__main__":
    # 测试自定义SEA生成器
    print("自定义SEA生成器测试")
    print("=" * 50)
    
    for variant in [0, 1, 2]:
        stats = get_sea_class_distribution(variant)
        print(f"Variant {variant} (threshold={stats['threshold']}):")
        print(f"  Class 0 (多数类): {stats['class_0_count']} ({stats['class_0_ratio']:.3f})")
        print(f"  Class 1 (少数类): {stats['class_1_count']} ({stats['class_1_ratio']:.3f})")
        print(f"  不平衡比例 (1:0): {stats['imbalance_ratio']:.3f}")
        print()
    
    # 测试样本生成
    print("样本生成测试:")
    generator = CustomSEA(variant=0, seed=42)
    for i in range(5):
        x, y = next(generator)
        print(f"  样本 {i+1}: x={x}, y={y}")
