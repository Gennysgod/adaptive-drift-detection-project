"""
实验主程序模块
功能：整合所有模块，执行完整的DDM基线实验
"""

import sys
import os

# 添加项目根目录到路径，以便导入其他模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_generator import generate_sea_data
from models.online_bagging import create_online_bagging_model
from detectors.ddm_detector import DDMWrapper
from evaluation.evaluator import Evaluator


def run():
    """
    执行DDM基线实验
    """
    print("开始执行DDM基线实验...")

    # 设置实验参数
    n_samples = 100000
    results_filepath = 'results/ddm_sea_baseline.csv'

    print(f"实验参数:")
    print(f"  样本数量: {n_samples}")
    print(f"  结果文件: {results_filepath}")

    # 初始化所有组件
    print("\n初始化组件...")
    data_generator = generate_sea_data(n_samples)
    model = create_online_bagging_model()
    detector = DDMWrapper()
    evaluator = Evaluator(results_filepath)

    print("组件初始化完成")

    # 主实验循环
    print(f"\n开始处理 {n_samples} 个样本...")

    for step, (x, y_true) in enumerate(data_generator):
        # 预测
        y_pred = model.predict_one(x)

        # 更新漂移检测器
        detector.update(y_true, y_pred)
        drift_detected = detector.detected_change()

        # 在线学习
        model.learn_one(x, y_true)

        # 记录结果
        evaluator.record(step, y_true, y_pred, drift_detected)

        # 进度显示
        if (step + 1) % 10000 == 0:
            print(f"  已处理: {step + 1}/{n_samples} 样本")

    # 保存结果
    print(f"\n实验完成，正在保存结果...")
    evaluator.save()

    print("DDM基线实验执行完毕！")


if __name__ == '__main__':
    run()