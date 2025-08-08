"""
在线集成模型模块
功能：封装 River 的 OnlineBaggingClassifier 为统一接口
"""

from river.ensemble import BaggingClassifier
from river.tree import HoeffdingTreeClassifier


def create_online_bagging_model() -> BaggingClassifier:
    """
    创建在线装袋分类器模型

    Returns:
        BaggingClassifier: 配置好的在线装袋分类器
    """
    # 使用 Hoeffding 树作为基分类器，50个模型集成，固定种子确保可复现
    model = BaggingClassifier(
        model=HoeffdingTreeClassifier(),
        n_models=50,
        seed=42
    )

    return model