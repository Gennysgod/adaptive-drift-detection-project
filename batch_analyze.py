#!/usr/bin/env python3
"""
批量分析脚本 - 为所有场景生成汇总报告和可视化图表
功能：自动处理results目录下的所有场景，生成标准化报告
"""

import os
import subprocess
import sys


def batch_analyze_all_scenarios(results_dir: str = 'results'):
    """
    批量分析所有场景
    
    Args:
        results_dir: 结果目录路径
    """
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return
    
    # 扫描所有场景目录
    scenario_dirs = [d for d in os.listdir(results_dir) 
                    if os.path.isdir(os.path.join(results_dir, d)) and not d.startswith('.')]
    
    if not scenario_dirs:
        print("No scenario directories found")
        return
    
    print(f"Found {len(scenario_dirs)} scenario directories")
    print("=" * 60)
    
    success_count = 0
    
    for scenario_name in scenario_dirs:
        scenario_path = os.path.join(results_dir, scenario_name)
        print(f"\nProcessing scenario: {scenario_name}")
        print("-" * 40)
        
        try:
            # 生成可视化图表（简化版，无阴影）
            print("Generating visualization plots...")
            result = subprocess.run([
                sys.executable, 'visualization/plot_results.py',
                '--scenario', scenario_name
            ], capture_output=True, text=True, cwd='.')

            if result.returncode == 0:
                print("✓ Visualization plots generated successfully")
            else:
                print(f"✗ Failed to generate plots: {result.stderr}")
                continue

            # 生成汇总表格（自动集成）
            print("Generating summary table...")
            result = subprocess.run([
                sys.executable, 'evaluation/summarize_results.py',
                '--scenario_dir', scenario_path
            ], capture_output=True, text=True, cwd='.')

            if result.returncode == 0:
                print("✓ Summary table generated successfully")
                # 显示汇总表格内容
                print("Summary table content:")
                print(result.stdout)
                success_count += 1
            else:
                print(f"✗ Failed to generate summary table: {result.stderr}")

        except Exception as e:
            print(f"✗ Error processing scenario {scenario_name}: {e}")
    
    print(f"\n" + "=" * 60)
    print(f"Batch analysis completed!")
    print(f"Successfully processed: {success_count}/{len(scenario_dirs)} scenarios")
    
    # 显示生成的文件
    print(f"\nGenerated files:")
    for scenario_name in scenario_dirs:
        scenario_path = os.path.join(results_dir, scenario_name)
        summary_file = os.path.join(scenario_path, 'summary.csv')
        metrics_plot = os.path.join(scenario_path, f'{scenario_name}_metrics_comparison.png')
        drift_plot = os.path.join(scenario_path, f'{scenario_name}_drift_detection.png')
        
        print(f"\n{scenario_name}:")
        if os.path.exists(summary_file):
            print(f"  ✓ {summary_file}")
        if os.path.exists(metrics_plot):
            print(f"  ✓ {metrics_plot}")
        if os.path.exists(drift_plot):
            print(f"  ✓ {drift_plot}")


def print_summary_tables(results_dir: str = 'results'):
    """
    打印所有场景的汇总表格
    
    Args:
        results_dir: 结果目录路径
    """
    scenario_dirs = [d for d in os.listdir(results_dir) 
                    if os.path.isdir(os.path.join(results_dir, d)) and not d.startswith('.')]
    
    print("\n" + "=" * 80)
    print("ALL SCENARIOS SUMMARY TABLES")
    print("=" * 80)
    
    for scenario_name in scenario_dirs:
        summary_file = os.path.join(results_dir, scenario_name, 'summary.csv')
        
        if os.path.exists(summary_file):
            print(f"\n表X: {scenario_name}场景下的聚合性能指标")
            print("=" * (len(scenario_name) + 20))
            
            try:
                import pandas as pd
                df = pd.read_csv(summary_file)
                print(df.to_string(index=False))
            except Exception as e:
                print(f"Error reading summary file: {e}")
        else:
            print(f"\n{scenario_name}: Summary file not found")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='批量分析所有实验场景')
    parser.add_argument('--results_dir', default='results', help='结果目录路径')
    parser.add_argument('--action', choices=['analyze', 'summary', 'both'], 
                       default='both', help='执行操作类型')
    
    args = parser.parse_args()
    
    if args.action in ['analyze', 'both']:
        batch_analyze_all_scenarios(args.results_dir)
    
    if args.action in ['summary', 'both']:
        print_summary_tables(args.results_dir)


if __name__ == '__main__':
    main()
