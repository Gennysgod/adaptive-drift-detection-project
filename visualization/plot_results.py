#!/usr/bin/env python3
"""
结果可视化 - 生成性能对比图表
功能：为实验结果生成时间序列图和性能对比图
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import numpy as np

# 设置matplotlib后端，避免GUI依赖
plt.switch_backend('Agg')























def plot_scenario_comparison(scenario_dir: str, save_plots: bool = True):
    """
    为单个场景生成检测器对比图

    Args:
        scenario_dir: 场景结果目录，如 results/sea_static_moderate_imbalance/
        save_plots: 是否保存图片文件
    """
    if not os.path.exists(scenario_dir):
        print(f"Scenario directory not found: {scenario_dir}")
        return

    scenario_name = os.path.basename(scenario_dir)
    print(f"Generating comparison plots for scenario: {scenario_name}")

    # 扫描所有检测器子目录
    detector_dirs = [d for d in os.listdir(scenario_dir)
                    if os.path.isdir(os.path.join(scenario_dir, d))]

    if not detector_dirs:
        print(f"No detector result directories found")
        return
    
    # 加载所有检测器的数据
    all_data = {}
    for detector_name in detector_dirs:
        detector_dir = os.path.join(scenario_dir, detector_name)
        detector_data = _load_detector_data(detector_dir, scenario_name, apply_recall_reset=True)
        if detector_data is not None:
            all_data[detector_name] = detector_data
    
    if not all_data:
        print(f"No valid experimental data found")
        return

    # 生成对比图
    _plot_metrics_comparison(all_data, scenario_name, save_plots, scenario_dir)
    _plot_drift_detection_comparison(all_data, scenario_name, save_plots, scenario_dir)


def _load_detector_data(detector_dir: str, scenario_name: str = None, apply_recall_reset: bool = False) -> pd.DataFrame:
    """加载单个检测器的所有运行数据"""
    csv_files = [f for f in os.listdir(detector_dir) if f.endswith('.csv')]

    if not csv_files:
        return None

    # 加载所有运行的数据
    all_runs = []
    for csv_file in csv_files:
        csv_path = os.path.join(detector_dir, csv_file)
        try:
            df = pd.read_csv(csv_path)
            run_id = csv_file.replace('.csv', '').replace('run_', '')
            df['run_id'] = run_id

            # 如果需要应用recall重置逻辑，在聚合前对每个运行单独处理
            if apply_recall_reset and scenario_name:
                df = _apply_recall_reset_to_single_run(df, scenario_name)

            all_runs.append(df)
        except Exception as e:
            print(f"Failed to load file {csv_path}: {e}")
            continue

    if not all_runs:
        return None
    
    # 合并所有运行数据
    combined_df = pd.concat(all_runs, ignore_index=True)
    
    # 计算平均值和置信区间
    metrics_cols = ['minority_recall', 'g_mean', 'prequential_auc']
    grouped = combined_df.groupby('timestep')[metrics_cols].agg(['mean', 'std', 'count']).reset_index()
    
    # 计算95%置信区间
    for metric in metrics_cols:
        grouped[f'{metric}_ci_lower'] = grouped[(metric, 'mean')] - 1.96 * grouped[(metric, 'std')] / np.sqrt(grouped[(metric, 'count')])
        grouped[f'{metric}_ci_upper'] = grouped[(metric, 'mean')] + 1.96 * grouped[(metric, 'std')] / np.sqrt(grouped[(metric, 'count')])
    
    # 简化列名
    grouped.columns = ['_'.join(col).strip() if col[1] else col[0] for col in grouped.columns.values]
    grouped = grouped.rename(columns={'timestep_': 'timestep'})
    
    # 添加漂移检测信息
    drift_info = combined_df.groupby('timestep')['is_drift_detected'].any().reset_index()
    drift_info.columns = ['timestep', 'drift_detected']
    grouped = grouped.merge(drift_info, on='timestep', how='left')
    
    # 添加真实漂移信息
    real_drift_info = combined_df.groupby('timestep')['is_real_drift'].any().reset_index()
    real_drift_info.columns = ['timestep', 'real_drift']
    grouped = grouped.merge(real_drift_info, on='timestep', how='left')
    
    return grouped


def _apply_recall_reset_to_single_run(data: pd.DataFrame, scenario_name: str) -> pd.DataFrame:
    """
    对单个运行的Class 1 Prequential Recall应用重置逻辑

    Args:
        data: 单个运行的原始数据DataFrame
        scenario_name: 场景名称，用于获取漂移点配置

    Returns:
        pd.DataFrame: 应用重置逻辑后的数据副本
    """
    # 创建数据副本，避免修改原始数据
    data_copy = data.copy()

    try:
        # 获取场景配置中的真实漂移点
        import sys
        import os
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from configs.scenarios_config import get_scenario_by_name
        scenario_config = get_scenario_by_name(scenario_name)['config']
        drift_schedule = scenario_config.get('drift_schedule', [])

        # 过滤出真实漂移点（drift_point > 0）
        real_drift_points = set(drift['drift_point'] for drift in drift_schedule if drift['drift_point'] > 0)

        if not real_drift_points:
            return data_copy

        # 重新计算minority_recall，在每个真实漂移点重置TP和FN
        current_tp = 0
        current_fn = 0

        # 按时间步顺序遍历数据
        for idx in data_copy.index:
            row = data_copy.loc[idx]
            timestep = row['timestep']

            # 检查是否到达漂移点，如果是则重置计数器
            if timestep in real_drift_points:
                current_tp = 0
                current_fn = 0

            # 根据当前时间步的y_true和y_pred更新TP和FN
            y_true = row['y_true']
            y_pred = row['y_pred']

            # 只关心class 1的TP和FN
            if y_true == 1:
                if y_pred == 1:
                    current_tp += 1
                else:
                    current_fn += 1

            # 重新计算recall
            if current_tp + current_fn > 0:
                new_recall = current_tp / (current_tp + current_fn)
            else:
                new_recall = 0.0

            # 更新数据副本中的recall值
            data_copy.at[idx, 'minority_recall'] = new_recall

    except Exception as e:
        # 如果重置逻辑失败，静默返回原始数据
        return data

    return data_copy





def _plot_metrics_comparison(all_data: Dict[str, pd.DataFrame], scenario_name: str,
                           save_plots: bool, output_dir: str):
    """生成指标对比图"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle(f'Performance Metrics Comparison - {scenario_name}', fontsize=16)

    metrics = [
        ('minority_recall_mean', 'Minority Class Recall'),
        ('prequential_auc_mean', 'Prequential AUC'),
        ('g_mean_mean', 'G-mean')
    ]

    colors = plt.cm.Set1(np.linspace(0, 1, len(all_data)))

    for i, (metric_col, metric_name) in enumerate(metrics):
        ax = axes[i]

        for j, (detector_name, data) in enumerate(all_data.items()):
            # 绘制主线（清晰的平均值曲线，无阴影）
            # Class 1 Prequential Recall的重置逻辑已在数据加载时应用
            ax.plot(data['timestep'], data[metric_col],
                   label=detector_name, color=colors[j], linewidth=1.5, linestyle='--', alpha=0.9)

        # 移除所有漂移点标记
        # _mark_real_drifts(ax, all_data)  # 已移除

        ax.set_ylabel(metric_name)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel('Time Step')
    plt.tight_layout()

    if save_plots:
        plot_path = os.path.join(output_dir, f'{scenario_name}_metrics_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved metrics comparison plot: {plot_path}")

    plt.close()  # 关闭图形，避免显示


def _plot_drift_detection_comparison(all_data: Dict[str, pd.DataFrame], scenario_name: str,
                                   save_plots: bool, output_dir: str):
    """生成漂移检测对比图"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    fig.suptitle(f'Drift Detection Comparison - {scenario_name}', fontsize=16)

    colors = plt.cm.Set1(np.linspace(0, 1, len(all_data)))

    for i, (detector_name, data) in enumerate(all_data.items()):
        # 找到检测到漂移的时间点
        drift_points = data[data['drift_detected'] == True]['timestep'].values

        # 在图上标记检测点
        for point in drift_points:
            ax.axvline(x=point, color=colors[i], alpha=0.7, linestyle='--',
                      label=f'{detector_name} Detection' if point == drift_points[0] else "")

    # 标记真实漂移点
    _mark_real_drifts(ax, all_data, style='solid')

    ax.set_xlabel('Time Step')
    ax.set_ylabel('Drift Detection')
    ax.grid(True, alpha=0.3)
    ax.legend()

    if save_plots:
        plot_path = os.path.join(output_dir, f'{scenario_name}_drift_detection.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved drift detection plot: {plot_path}")

    plt.close()  # 关闭图形，避免显示


def _mark_real_drifts(ax, all_data: Dict[str, pd.DataFrame], style: str = 'solid'):
    """在图上标记真实漂移点"""
    # 从任意一个检测器的数据中获取真实漂移点
    sample_data = next(iter(all_data.values()))
    real_drift_points = sample_data[sample_data['real_drift'] == True]['timestep'].values

    for point in real_drift_points:
        ax.axvline(x=point, color='red', linewidth=1.5, linestyle=style, alpha=0.8,
                  label='Real Drift' if point == real_drift_points[0] else "")


def plot_all_scenarios(results_dir: str = 'results'):
    """为所有场景生成对比图"""
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return

    scenario_dirs = [d for d in os.listdir(results_dir)
                    if os.path.isdir(os.path.join(results_dir, d))]

    print(f"Found {len(scenario_dirs)} scenario directories")

    for scenario_name in scenario_dirs:
        scenario_path = os.path.join(results_dir, scenario_name)
        print(f"\nProcessing scenario: {scenario_name}")
        plot_scenario_comparison(scenario_path)


if __name__ == '__main__':
    # 测试可视化功能
    import argparse

    parser = argparse.ArgumentParser(description='实验结果可视化')
    parser.add_argument('--results_dir', default='results', help='结果目录路径')
    parser.add_argument('--scenario', help='特定场景名称')

    args = parser.parse_args()

    if args.scenario:
        scenario_path = os.path.join(args.results_dir, args.scenario)
        plot_scenario_comparison(scenario_path)
    else:
        plot_all_scenarios(args.results_dir)
