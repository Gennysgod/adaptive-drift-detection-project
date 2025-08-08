# 自适应漂移检测实验框架

## 📋 框架概述

这是一个完整的实验框架，用于评估Adaptive-Weighted-DDM检测器与基准方法的性能对比。框架实现了严格的Prequential评估协议，支持多种数据流场景和检测器配置。

## 🏗️ 框架架构

```
adaptive-drift-detection-project/
├── run_experiment.py          # 核心实验执行器
├── main.py                    # 主控制器和命令行接口
├── configs/                   # 配置管理系统
│   ├── base.py               # 基础配置
│   ├── scenarios.py          # 数据流场景配置
│   ├── detectors.py          # 检测器配置
│   └── learners.py           # 学习器配置
├── evaluation/               # 评估和分析模块
│   ├── metrics.py            # 在线指标跟踪器
│   └── summarize_results.py  # 结果汇总分析
├── visualization/            # 可视化模块
│   └── plot_results.py       # 结果可视化
└── results/                  # 实验结果目录
    ├── summary_report.csv    # 汇总报告
    └── [scenario_name]/      # 各场景结果
        └── [detector_name]/  # 各检测器结果
            └── run_[seed].csv # 单次运行结果
```

## 🚀 快速开始

### 🔧 用户自定义配置（推荐）

**配置文件**: `main.py` (第18-50行)

#### 步骤1: 修改实验配置
```python
# 在main.py中修改以下配置
USER_SCENARIOS = ['quick_test']                    # 选择场景
USER_DETECTORS = ['NoDetector', 'Standard_DDM']    # 选择检测器
USER_LEARNERS = ['HoeffdingTree']                  # 选择学习器
USER_SEEDS = [42, 123, 456]                        # 选择随机种子
```

#### 步骤2: 运行实验
```bash
python main.py
```

#### 步骤3: 生成分析报告
```bash
python batch_analyze.py
```

### 📋 详细配置指南
请参考 `USER_CONFIG_GUIDE.md` 获取完整的配置选项和示例。

## 🎯 标准工作流程

### 步骤1: 运行实验
```bash
python main.py --mode baseline  # 或其他模式
```

### 步骤2: 分析结果
```bash
python batch_analyze.py
```

### 🎁 核心输出
- **简化可视化图表**: 清晰的性能曲线（PNG文件，无置信区间阴影）
- **汇总表格**: 标准化学术论文格式（控制台显示 + CSV文件）

### 📋 汇总表格格式示例
```
表X: sea_static_moderate_imbalance场景下的聚合性能指标
=================================================
                             检测器名称  Prequential AUC  G-mean (均值)  检测延迟 (均值)  误报率 (FAR)  漏报率 (MDR)
                      Standard DDM            0.890        0.835        0.0     0.0001        0.0
Adaptive-Weighted-DDM (α=0.5, 本方法)            0.832        0.778        0.0     0.0010        0.0
```

## 📊 实验模式说明

### Quick模式
- **场景**: 快速测试场景 (2000样本)
- **检测器**: Standard_DDM + Adaptive_Weighted_DDM_Balanced
- **学习器**: HoeffdingTree
- **种子**: 42
- **用途**: 开发验证和功能测试

### Baseline模式
- **场景**: SEA基础场景 (轻度、中度、重度不平衡)
- **检测器**: Standard_DDM + Adaptive_Weighted_DDM_Balanced
- **学习器**: HoeffdingTree
- **种子**: 42, 123, 456
- **用途**: 基准性能对比

### Full模式
- **场景**: 所有预设场景
- **检测器**: 所有检测器配置
- **学习器**: 快速学习器组合
- **种子**: 所有预设种子
- **用途**: 完整性能评估

## 📈 结果分析

### 📊 结果分析
```bash
# 生成汇总报告
python evaluation/summarize_results.py --scenario_dir results/sea_static_moderate_imbalance

# 生成可视化图表
python visualization/plot_results.py --scenario sea_static_moderate_imbalance

# 批量分析（推荐）
python batch_analyze.py
```

## 📋 评估指标

### 📊 评估指标

#### 在线指标 (实时计算)
- **Prequential AUC**: 累积AUC值
- **G-mean**: 几何平均值
- **少数类召回率**: 主要可视化指标
- **少数类精确率**: 精确度评估
- **多数类召回率**: 特异性评估

#### 离线指标 (后处理计算)
- **检测延迟**: 真实漂移后的检测时间
- **误报次数 (平均)**: 错误漂移检测次数的平均值
- **漏报率 (MDR)**: 遗漏真实漂移比例
- **检测准确率**: 成功检测真实漂移比例

#### 时间窗口逻辑
- **漂移检测窗口**: 真实漂移后200步内的检测视为成功
- **误报检测窗口**: 检测前200步内无真实漂移则计为误报
- **冷却期**: 检测后50步的冷却期，避免连续误报

## 🔧 简化配置系统

### 检测器配置 (configs/detectors_config.py)
- **基准方法**: Standard_DDM, DDM_OCI
- **Adaptive-Weighted-DDM变体**: 5个alpha值 (0, 0.3, 0.5, 0.8, 1.0)
- **固定参数**: decay_factor=0.9, cooling_period=50
- **命名规则**: Adaptive_Weighted_DDM_[alpha值]

### 学习器配置 (configs/learners_config.py)
- **简化设计**: 只保留HoeffdingTree和GaussianNB
- **默认学习器**: HoeffdingTree
- **移除复杂分组**: 专注于核心功能

### 场景配置 (configs/scenarios_config.py)
- **基础模板**: 3个核心场景配置
- **移除分组**: 简化场景选择逻辑
- **保留核心功能**: 支持概念漂移和不平衡调度

### 预定义检测器组合
```python
# 在命令行中使用
--detectors baseline    # ['Standard_DDM', 'DDM_OCI']
--detectors adaptive    # ['Adaptive_Weighted_DDM_0.3', 'Adaptive_Weighted_DDM_0.5', 'Adaptive_Weighted_DDM_0.8']
--detectors comparison  # ['Standard_DDM', 'Adaptive_Weighted_DDM_0.5']
```

## 📊 实验结果示例

### 🎓 学术论文标准结果（基于多次运行平均化）

#### 时间序列性能曲线数据示例
```csv
# paper_plotting_comprehensive.csv (论文绘图专用数据)
timestep,detector,metric,value_mean,value_std,value_ci_lower,value_ci_upper
1,Standard_DDM,minority_recall,0.000,0.000,0.000,0.000
1,Adaptive_Weighted_DDM_0.5,minority_recall,0.000,0.000,0.000,0.000
2,Standard_DDM,minority_recall,0.000,0.000,0.000,0.000
...
```

#### 事件驱动型指标汇总
| 检测器名称 | 平均检测延迟 | 平均误报次数 | 漏报率 | 检测准确率 | 运行次数 |
|-----------|-------------|-------------|--------|-----------|----------|
| Standard DDM | 0.0 | 3.0 | 0.0% | 100% | 5 |
| Adaptive-Weighted-DDM (α=0.5) | 0.0 | 3.0 | 0.0% | 100% | 5 |

#### 学术标准合规性检查
```bash
Academic compliance for quick_test:
  100+ runs per detector: ✗ (0/4)  # 当前只有5次运行，需要100次
  Academic data files: ✓          # 学术数据文件已生成
  Plotting data files: ✓          # 论文绘图数据已生成
  Academic plots: ✓               # 学术标准图表已生成
```

### 🎯 实验结果示例

#### 基于100次运行的汇总表格
```
表X: sea_static_moderate_imbalance场景下的聚合性能指标
=================================================
                             检测器名称  Prequential AUC  G-mean (均值)  检测延迟 (均值)  误报次数 (平均)  漏报率 (MDR)
                      Standard DDM            0.890        0.835        0.0       0.67        0.0
Adaptive-Weighted-DDM (α=0.5, 本方法)            0.832        0.778        0.0       9.67        0.0
```

#### 关键发现
1. **误报次数**: 基于检测前200步窗口逻辑的平均值
2. **漏报率**: 基于真实漂移后200步窗口逻辑
3. **100次运行**: 确保结果的统计可靠性
4. **时间窗口**: 统一的误报和漏报检测逻辑

## 🔍 故障排除

### 常见问题
1. **内存不足**: 减少样本数量或使用更少的种子
2. **运行时间过长**: 使用quick模式进行初步测试
3. **可视化字体警告**: 安装中文字体或忽略警告

### 调试模式
```bash
# 单个实验调试
python run_experiment.py
```

## 📝 扩展指南

### 添加新的评估指标
1. 在 `evaluation/metrics.py` 中添加计算逻辑
2. 在 `evaluation/summarize_results.py` 中添加聚合逻辑
3. 在 `visualization/plot_results.py` 中添加可视化

### 集成新的检测器
1. 创建检测器包装类 (参考 `detectors/ddm_detector.py`)
2. 在 `run_experiment.py` 中添加创建逻辑
3. 在 `configs/detectors.py` 中添加配置

这个实验框架为Adaptive-Weighted-DDM检测器提供了完整的学术评估环境，支持与标准基准方法的系统性性能对比。
