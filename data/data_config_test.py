#!/usr/bin/env python3
"""
数据配置测试工具
功能：综合测试数据生成器配置，验证概念漂移和类不平衡控制
"""

from typing import Dict, List, Any
import numpy as np
from .data_generator import create_datastream, evaluate_distribution_quality


def test_data_configuration(config: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
    """
    测试数据配置并生成详细报告
    
    Args:
        config: 数据流配置字典
        verbose: 是否输出详细信息
        
    Returns:
        Dict[str, Any]: 测试结果报告
    """
    if verbose:
        print("=" * 60)
        print("数据配置测试报告")
        print("=" * 60)
        print(f"配置名称: {config.get('name', 'Unknown')}")
        print(f"总样本数: {config['total_samples']}")
        print(f"基础生成器: {config['base_generator']}")
        print()
    
    # 生成数据流
    try:
        datastream = create_datastream(config)
        samples = list(datastream)
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'config': config
        }
    
    if verbose:
        print(f"成功生成 {len(samples)} 个样本")
        print()
    
    # 分析概念漂移
    drift_analysis = analyze_concept_drift(samples, config, verbose)
    
    # 分析类不平衡
    imbalance_analysis = analyze_class_imbalance(samples, config, verbose)
    
    # 生成综合报告
    report = {
        'success': True,
        'config': config,
        'total_samples_generated': len(samples),
        'drift_analysis': drift_analysis,
        'imbalance_analysis': imbalance_analysis,
        'overall_assessment': generate_overall_assessment(drift_analysis, imbalance_analysis)
    }
    
    if verbose:
        print_overall_assessment(report['overall_assessment'])
    
    return report


def analyze_concept_drift(samples: List, config: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
    """
    分析概念漂移实现效果

    Args:
        samples: 生成的样本列表
        config: 配置字典
        verbose: 是否输出详细信息

    Returns:
        Dict[str, Any]: 概念漂移分析结果
    """
    drift_schedule = config.get('drift_schedule', [])

    if verbose:
        print("概念漂移分析:")
        print("-" * 30)

    if not drift_schedule:
        if verbose:
            print("  无概念漂移配置")
        return {'has_drift': False, 'drift_points': []}

    # 过滤掉drift_point=0的初始概念配置，只保留真实的概念漂移点
    real_drift_schedule = [drift for drift in drift_schedule if drift['drift_point'] > 0]

    if not real_drift_schedule:
        if verbose:
            print("  只有初始概念配置，无真实概念漂移")
        return {'has_drift': False, 'drift_points': []}
    
    # 检测实际漂移点
    detected_drifts = []
    current_concept = None
    
    for i, (x, y, metadata) in enumerate(samples):
        concept = metadata.get('current_concept')
        is_real_drift = metadata.get('is_real_drift', False)
        
        if current_concept is None:
            current_concept = concept
        elif concept != current_concept:
            detected_drifts.append({
                'position': i + 1,
                'from_concept': current_concept,
                'to_concept': concept,
                'is_real_drift': is_real_drift
            })
            current_concept = concept
    
    # 对比配置与实际（只对比真实的概念漂移点）
    drift_comparison = []
    for drift_config in real_drift_schedule:
        expected_point = drift_config['drift_point']
        expected_concept = drift_config['concept']

        # 查找最接近的实际漂移
        closest_drift = None
        min_distance = float('inf')

        for detected in detected_drifts:
            distance = abs(detected['position'] - expected_point)
            if distance < min_distance:
                min_distance = distance
                closest_drift = detected

        drift_comparison.append({
            'expected_point': expected_point,
            'expected_concept': expected_concept,
            'actual_point': closest_drift['position'] if closest_drift else None,
            'actual_concept': closest_drift['to_concept'] if closest_drift else None,
            'position_error': min_distance if closest_drift else None
        })
    
    if verbose:
        for i, comparison in enumerate(drift_comparison):
            print(f"  漂移 {i+1}:")
            print(f"    预期: 位置 {comparison['expected_point']}, 概念 {comparison['expected_concept']}")
            if comparison['actual_point']:
                print(f"    实际: 位置 {comparison['actual_point']}, 概念 {comparison['actual_concept']}")
                print(f"    位置误差: {comparison['position_error']} 步")
            else:
                print(f"    实际: 未检测到漂移")
        print()
    
    return {
        'has_drift': len(real_drift_schedule) > 0,
        'expected_drifts': len(real_drift_schedule),
        'detected_drifts': len(detected_drifts),
        'drift_points': detected_drifts,
        'drift_comparison': drift_comparison
    }


def analyze_class_imbalance(samples: List, config: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
    """
    分析类不平衡实现效果
    
    Args:
        samples: 生成的样本列表
        config: 配置字典
        verbose: 是否输出详细信息
        
    Returns:
        Dict[str, Any]: 类不平衡分析结果
    """
    imbalance_schedule = config.get('imbalance_schedule', [])
    
    if verbose:
        print("类不平衡分析:")
        print("-" * 30)
    
    if not imbalance_schedule:
        if verbose:
            print("  无类不平衡配置")
        return {'has_imbalance_control': False}
    
    # 分析每个时间段的不平衡比例
    segment_analysis = []
    
    # 添加起始点和结束点
    change_points = [1] + [item['change_point'] for item in imbalance_schedule] + [len(samples) + 1]
    change_points = sorted(list(set(change_points)))
    
    for i in range(len(change_points) - 1):
        start_pos = change_points[i]
        end_pos = change_points[i + 1]
        
        # 获取该段的目标不平衡比例
        target_ir = 1.0  # 默认平衡
        for schedule_item in imbalance_schedule:
            if schedule_item['change_point'] <= start_pos:
                target_ir = schedule_item['imbalance_ratio']
        
        # 提取该段的样本
        segment_samples = []
        for j, (x, y, metadata) in enumerate(samples):
            if start_pos <= j + 1 < end_pos:
                segment_samples.append((x, y, metadata))
        
        if segment_samples:
            # 评估该段的分布质量
            quality_metrics = evaluate_distribution_quality(segment_samples, target_ir)
            
            segment_analysis.append({
                'start_position': start_pos,
                'end_position': end_pos - 1,
                'segment_length': len(segment_samples),
                'target_ir': target_ir,
                'quality_metrics': quality_metrics
            })
    
    if verbose:
        for i, segment in enumerate(segment_analysis):
            metrics = segment['quality_metrics']
            print(f"  时间段 {i+1} (位置 {segment['start_position']}-{segment['end_position']}):")
            print(f"    目标IR: {segment['target_ir']:.3f}")
            print(f"    实际IR: {metrics['actual_ir']:.3f}")
            print(f"    相对误差: {metrics['relative_error_percent']:.1f}%")
            print(f"    少数类样本: {metrics['minority_count']}/{metrics['total_samples']} ({metrics['minority_ratio']:.3f})")
            print(f"    质量评估: {metrics['quality_assessment']}")
            print()
    
    return {
        'has_imbalance_control': True,
        'total_segments': len(segment_analysis),
        'segment_analysis': segment_analysis
    }


def generate_overall_assessment(drift_analysis: Dict, imbalance_analysis: Dict) -> Dict[str, Any]:
    """
    生成综合评估结果
    
    Args:
        drift_analysis: 概念漂移分析结果
        imbalance_analysis: 类不平衡分析结果
        
    Returns:
        Dict[str, Any]: 综合评估结果
    """
    assessment = {
        'drift_success': True,
        'imbalance_success': True,
        'overall_success': True,
        'issues': []
    }
    
    # 评估概念漂移
    if drift_analysis['has_drift']:
        if drift_analysis['expected_drifts'] != drift_analysis['detected_drifts']:
            assessment['drift_success'] = False
            assessment['issues'].append(f"概念漂移数量不匹配: 预期{drift_analysis['expected_drifts']}, 实际{drift_analysis['detected_drifts']}")
    
    # 评估类不平衡
    if imbalance_analysis['has_imbalance_control']:
        poor_segments = 0
        for segment in imbalance_analysis['segment_analysis']:
            if segment['quality_metrics']['quality_assessment'] == 'Poor':
                poor_segments += 1
        
        if poor_segments > 0:
            assessment['imbalance_success'] = False
            assessment['issues'].append(f"有{poor_segments}个时间段的不平衡控制质量较差")
    
    assessment['overall_success'] = assessment['drift_success'] and assessment['imbalance_success']
    
    return assessment


def print_overall_assessment(assessment: Dict[str, Any]):
    """打印综合评估结果"""
    print("综合评估:")
    print("-" * 30)
    print(f"概念漂移: {'✓ 成功' if assessment['drift_success'] else '✗ 失败'}")
    print(f"类不平衡: {'✓ 成功' if assessment['imbalance_success'] else '✗ 失败'}")
    print(f"总体评估: {'✓ 成功' if assessment['overall_success'] else '✗ 失败'}")
    
    if assessment['issues']:
        print("\n发现的问题:")
        for issue in assessment['issues']:
            print(f"  - {issue}")
    print()


def create_custom_config(name: str, total_samples: int, base_generator: str,
                        drift_points: List[int], concepts: List[int],
                        imbalance_points: List[int], imbalance_ratios: List[float],
                        seed: int = 42) -> Dict[str, Any]:
    """
    创建自定义数据配置
    
    Args:
        name: 配置名称
        total_samples: 总样本数
        base_generator: 基础生成器 ('SEA' 或 'STAGGER')
        drift_points: 漂移点位置列表
        concepts: 对应的概念列表
        imbalance_points: 不平衡变化点位置列表
        imbalance_ratios: 对应的不平衡比例列表
        seed: 随机种子
        
    Returns:
        Dict[str, Any]: 数据配置字典
    """
    config = {
        'name': name,
        'seed': seed,
        'total_samples': total_samples,
        'base_generator': base_generator
    }
    
    # 构建漂移时间表
    if drift_points and concepts:
        if len(drift_points) != len(concepts):
            raise ValueError("漂移点数量与概念数量不匹配")
        
        drift_schedule = []
        for point, concept in zip(drift_points, concepts):
            drift_schedule.append({'drift_point': point, 'concept': concept})
        config['drift_schedule'] = drift_schedule
    
    # 构建不平衡时间表
    if imbalance_points and imbalance_ratios:
        if len(imbalance_points) != len(imbalance_ratios):
            raise ValueError("不平衡点数量与比例数量不匹配")
        
        imbalance_schedule = []
        for point, ratio in zip(imbalance_points, imbalance_ratios):
            imbalance_schedule.append({'change_point': point, 'imbalance_ratio': ratio})
        config['imbalance_schedule'] = imbalance_schedule
    
    return config


if __name__ == "__main__":
    # 测试示例
    print("数据配置测试工具演示")
    print("=" * 60)
    
    # 创建测试配置
    test_config = create_custom_config(
        name="测试配置",
        total_samples=1000,
        base_generator="SEA",
        drift_points=[0, 501],
        concepts=[3, 1],
        imbalance_points=[1],
        imbalance_ratios=[0.08]
    )
    
    # 运行测试
    result = test_data_configuration(test_config, verbose=True)
    
    print(f"测试结果: {'成功' if result['success'] else '失败'}")
    if not result['success']:
        print(f"错误信息: {result['error']}")
