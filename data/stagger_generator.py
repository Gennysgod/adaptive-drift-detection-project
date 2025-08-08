"""
自定义STAGGER数据生成器
基于River库的STAGGER实现，但允许自定义分类规则
"""

import random
from typing import Iterator, Tuple, Dict, Callable


class CustomSTAGGER:
    """
    自定义STAGGER数据生成器
    
    参照River库的STAGGER实现，但允许自定义分类规则
    原始River STAGGER的分类函数：
    - function 0: (size == 'small' and color == 'red') or (size == 'medium' and color == 'green')
    - function 1: (color == 'green') or (shape == 'circle')
    - function 2: (size == 'medium' or size == 'large') and (shape == 'circle' or shape == 'square')
    """
    
    def __init__(self, classification_function: int = 0, balance_classes: bool = False, seed: int = None):
        """
        初始化STAGGER生成器
        
        Args:
            classification_function: 分类函数编号 (0, 1, 2, ...)
            balance_classes: 是否平衡类别（原River参数，保持兼容性）
            seed: 随机种子
        """
        self.classification_function = classification_function
        self.balance_classes = balance_classes
        self.seed = seed
        
        # 定义属性值
        self.sizes = ['small', 'medium', 'large']
        self.colors = ['red', 'green', 'blue']
        self.shapes = ['circle', 'square', 'triangle']
        
        # 定义分类规则（可自定义）
        self.classification_rules = {
            0: self._rule_0,  # 原始River STAGGER function 0
            1: self._rule_1,  # 原始River STAGGER function 1
            2: self._rule_2,  # 原始River STAGGER function 2
            # 可以添加更多自定义规则
            3: self._rule_3,  # 自定义规则3
            4: self._rule_4,  # 自定义规则4
        }
        
        if classification_function not in self.classification_rules:
            raise ValueError(f"不支持的classification_function: {classification_function}，支持的值: {list(self.classification_rules.keys())}")
        
        self.rule_func = self.classification_rules[classification_function]
        
        # 初始化随机数生成器
        if seed is not None:
            random.seed(seed)
    
    def _rule_0(self, size: str, color: str, shape: str) -> int:
        """原始River STAGGER function 0"""
        return int((size == 'small' and color == 'red') or (size == 'medium' and color == 'green'))
    
    def _rule_1(self, size: str, color: str, shape: str) -> int:
        """原始River STAGGER function 1"""
        return int((color == 'green') or (shape == 'circle'))
    
    def _rule_2(self, size: str, color: str, shape: str) -> int:
        """原始River STAGGER function 2"""
        return int((size == 'medium' or size == 'large') and (shape == 'circle' or shape == 'square'))
    
    def _rule_3(self, size: str, color: str, shape: str) -> int:
        """自定义规则3: 蓝色或大尺寸"""
        return int(color == 'blue' or size == 'large')
    
    def _rule_4(self, size: str, color: str, shape: str) -> int:
        """自定义规则4: 小尺寸且三角形，或中等尺寸且红色"""
        return int((size == 'small' and shape == 'triangle') or (size == 'medium' and color == 'red'))
    
    def __iter__(self) -> Iterator[Tuple[Dict[str, str], int]]:
        """返回迭代器"""
        return self
    
    def __next__(self) -> Tuple[Dict[str, str], int]:
        """
        生成下一个样本
        
        Returns:
            Tuple[Dict[str, str], int]: (特征字典, 标签)
        """
        # 随机选择属性值
        size = random.choice(self.sizes)
        color = random.choice(self.colors)
        shape = random.choice(self.shapes)
        
        # 应用分类规则
        y = self.rule_func(size, color, shape)
        
        # 构建特征字典（与River格式兼容）
        features = {
            'size': size,
            'color': color,
            'shape': shape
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


def get_stagger_class_distribution(classification_function: int, n_samples: int = 10000) -> Dict[str, float]:
    """
    分析STAGGER生成器的类别分布
    
    Args:
        classification_function: 分类函数编号
        n_samples: 分析样本数
        
    Returns:
        Dict[str, float]: 类别分布统计
    """
    generator = CustomSTAGGER(classification_function=classification_function, seed=42)
    samples = generator.take(n_samples)
    
    labels = [sample[1] for sample in samples]
    class_0_count = labels.count(0)
    class_1_count = labels.count(1)
    
    return {
        'classification_function': classification_function,
        'total_samples': n_samples,
        'class_0_count': class_0_count,
        'class_1_count': class_1_count,
        'class_0_ratio': class_0_count / n_samples,
        'class_1_ratio': class_1_count / n_samples,
        'imbalance_ratio': class_1_count / class_0_count if class_0_count > 0 else float('inf')
    }


if __name__ == "__main__":
    # 测试自定义STAGGER生成器
    print("自定义STAGGER生成器测试")
    print("=" * 50)
    
    for func in [0, 1, 2, 3, 4]:
        try:
            stats = get_stagger_class_distribution(func)
            print(f"Function {func}:")
            print(f"  Class 0 (多数类): {stats['class_0_count']} ({stats['class_0_ratio']:.3f})")
            print(f"  Class 1 (少数类): {stats['class_1_count']} ({stats['class_1_ratio']:.3f})")
            print(f"  不平衡比例 (1:0): {stats['imbalance_ratio']:.3f}")
            print()
        except ValueError as e:
            print(f"Function {func}: {e}")
    
    # 测试样本生成
    print("样本生成测试:")
    generator = CustomSTAGGER(classification_function=0, seed=42)
    for i in range(5):
        x, y = next(generator)
        print(f"  样本 {i+1}: x={x}, y={y}")
