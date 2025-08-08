# 🔧 用户自定义配置指南

## 📍 配置位置

**文件**: `main.py`  
**配置区域**: 第18-50行（用户自定义配置区域）

## 🎯 配置格式

### 配置1: 选择场景
```python
USER_SCENARIOS = [
    'quick_test',                    # 快速测试场景
    'sea_static_moderate_imbalance', # 中度不平衡场景
    'sea_concept_drift',             # 概念漂移场景
]
```

**可用场景列表**:
- `'quick_test'` - 快速测试场景（2000样本）
- `'sea_static_moderate_imbalance'` - SEA静态中度不平衡场景
- `'sea_concept_drift'` - SEA概念漂移场景

### 配置2: 选择检测器
```python
USER_DETECTORS = [
    'NoDetector',                    # 无检测器（基准对照）
    'Standard_DDM',                  # 标准DDM
    'DDM_OCI',                       # DDM-OCI
    'Adaptive_Weighted_DDM_0.3',     # 自适应加权DDM (α=0.3)
    'Adaptive_Weighted_DDM_0.5',     # 自适应加权DDM (α=0.5)
    'Adaptive_Weighted_DDM_0.8',     # 自适应加权DDM (α=0.8)
]
```

**可用检测器列表**:
- `'NoDetector'` - 无检测器（基准对照实验）
- `'Standard_DDM'` - 标准DDM检测器
- `'DDM_OCI'` - DDM-OCI检测器
- `'Adaptive_Weighted_DDM_0'` - 自适应加权DDM (α=0.0)
- `'Adaptive_Weighted_DDM_0.3'` - 自适应加权DDM (α=0.3)
- `'Adaptive_Weighted_DDM_0.5'` - 自适应加权DDM (α=0.5)
- `'Adaptive_Weighted_DDM_0.8'` - 自适应加权DDM (α=0.8)
- `'Adaptive_Weighted_DDM_1.0'` - 自适应加权DDM (α=1.0)

### 配置3: 选择学习器
```python
USER_LEARNERS = [
    'HoeffdingTree',                 # 霍夫丁树
    'GaussianNB',                    # 高斯朴素贝叶斯
]
```

**可用学习器列表**:
- `'HoeffdingTree'` - 霍夫丁树分类器
- `'GaussianNB'` - 高斯朴素贝叶斯分类器

### 配置4: 选择随机种子
```python
# 选项1: 自定义种子列表
USER_SEEDS = [42, 123, 456]         

# 选项2: 使用预设的100个随机种子
USER_SEEDS = RANDOM_SEEDS          

# 选项3: 单个种子快速测试
USER_SEEDS = [42]                   
```

## 🚀 使用示例

### 示例1: 基准对照实验
```python
USER_SCENARIOS = ['quick_test']
USER_DETECTORS = ['NoDetector', 'Standard_DDM', 'Adaptive_Weighted_DDM_0.5']
USER_LEARNERS = ['HoeffdingTree']
USER_SEEDS = [42, 123, 456]
```

### 示例2: Alpha值敏感性分析
```python
USER_SCENARIOS = ['sea_static_moderate_imbalance']
USER_DETECTORS = [
    'Adaptive_Weighted_DDM_0.3',
    'Adaptive_Weighted_DDM_0.5',
    'Adaptive_Weighted_DDM_0.8'
]
USER_LEARNERS = ['HoeffdingTree']
USER_SEEDS = RANDOM_SEEDS  # 使用100个种子
```

### 示例3: 完整对比实验
```python
USER_SCENARIOS = ['quick_test', 'sea_static_moderate_imbalance']
USER_DETECTORS = [
    'NoDetector',
    'Standard_DDM',
    'DDM_OCI',
    'Adaptive_Weighted_DDM_0.5'
]
USER_LEARNERS = ['HoeffdingTree', 'GaussianNB']
USER_SEEDS = [42, 123, 456, 789, 999]
```

## 📊 运行实验

### 步骤1: 修改配置
在 `main.py` 第18-50行修改您的实验配置

### 步骤2: 运行实验
```bash
python main.py
```

### 步骤3: 生成分析报告
```bash
python batch_analyze.py
```

## 🎁 输出结果

### 实验结果文件
- `results/[场景名]/[检测器名]/run_[种子].csv` - 单次运行结果
- `results/[场景名]/summary.csv` - 汇总表格
- `results/[场景名]/[场景名]_metrics_comparison.png` - 性能对比图

### 汇总表格格式
```
检测器名称 | Prequential AUC | G-mean (均值) | 检测延迟 (均值) | 误报次数 (平均) | 漏报率 (MDR)
```

## ⚠️ 注意事项

1. **实验时间**: 使用100个种子会显著增加实验时间
2. **存储空间**: 大量实验会产生很多结果文件
3. **配置验证**: 框架会自动验证配置的有效性
4. **错误处理**: 无效的配置项会被跳过并显示警告

## 🔄 快速切换配置

您可以通过注释/取消注释来快速切换不同的实验配置：

```python
# 快速测试配置
USER_SCENARIOS = ['quick_test']
USER_SEEDS = [42]

# 完整实验配置
# USER_SCENARIOS = ['quick_test', 'sea_static_moderate_imbalance']
# USER_SEEDS = RANDOM_SEEDS
```
