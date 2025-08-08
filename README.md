# 自适应漂移检测项目

这是一个完整的自适应概念漂移检测项目，使用 River 库实现在线机器学习和漂移检测。

## 项目结构

```
adaptive-drift-detection-project/
├── data/
│   └── data_generator.py          # 数据生成模块
├── models/
│   └── online_bagging.py          # 在线集成模型模块
├── detectors/
│   └── ddm_detector.py            # ADWIN漂移检测器模块
├── evaluation/
│   └── evaluator.py               # 结果评估模块
├── experiments/
│   └── run_ddm_baseline.py        # 实验主程序
├── results/
│   └── ddm_sea_baseline.csv       # 实验结果文件
├── test_modules.py                # 模块测试脚本
├── analyze_results.py             # 结果分析脚本
└── README.md                      # 项目说明文档
```

## 模块说明

### 1. 数据生成模块 (data/data_generator.py)
- **功能**: 使用 River 库的 SEA 数据集生成概念漂移数据流
- **主要函数**: `generate_sea_data(n_samples: int)`
- **特点**: 
  - 使用 variant=0 生成无概念漂移的基线数据
  - 固定种子 seed=42 确保结果可复现
  - 返回 Python 生成器，支持流式处理

### 2. 在线集成模型模块 (models/online_bagging.py)
- **功能**: 封装 River 的 BaggingClassifier 为统一接口
- **主要函数**: `create_online_bagging_model()`
- **特点**:
  - 使用 Hoeffding 树作为基分类器
  - 10个模型集成提高预测性能
  - 支持在线学习和预测

### 3. DDM漂移检测器模块 (detectors/ddm_detector.py)
- **功能**: 实现经典的DDM (Drift Detection Method) 算法
- **主要类**: `DDM` (继承自 `river.base.DriftDetector`) 和 `DDMWrapper`
- **特点**:
  - 严格按照DDM算法原理实现，符合River生态系统
  - 基于分类器错误率的统计变化检测概念漂移
  - 支持警告和漂移两级检测阈值
  - 提供统一的接口便于扩展其他检测算法

### 4. 结果评估模块 (evaluation/evaluator.py)
- **功能**: 记录实验过程中的关键指标并保存为CSV文件
- **主要类**: `Evaluator`
- **特点**:
  - 记录每个时间步的预测结果和漂移检测状态
  - 自动创建结果目录
  - 支持CSV格式输出

### 5. 实验主程序模块 (experiments/run_ddm_baseline.py)
- **功能**: 整合所有模块，执行完整的基线实验
- **主要函数**: `run()`
- **特点**:
  - 处理100,000个样本的完整实验
  - 实时显示处理进度
  - 自动保存实验结果

## 使用方法

### 运行完整实验
```bash
python experiments/run_ddm_baseline.py
```

### 测试所有模块
```bash
python test_modules.py
```

### 分析实验结果
```bash
python analyze_results.py
```

## 实验结果

基于SEA数据集的基线实验结果：
- **总样本数**: 100,000
- **模型准确率**: 98.66%
- **总体错误率**: 1.34%
- **漂移检测次数**: 0次（符合预期，因为使用variant=0无概念漂移基线）
- **标签分布**: 标签0占31.92%，标签1占68.08%

**DDM算法验证**:
- 在合成概念漂移数据上成功检测到漂移
- 算法实现严格遵循DDM经典原理
- 支持警告和漂移两级检测机制

## 依赖库

- `river`: 在线机器学习库
- `pandas`: 数据分析库（用于结果分析）
- `numpy`: 数值计算库

## 安装依赖

```bash
pip install river pandas numpy
```

## DDM算法原理

DDM (Drift Detection Method) 是一种基于统计学的概念漂移检测算法：

### 核心思想
- 将分类器的每次预测视为伯努利试验：预测正确(0)或错误(1)
- 监控错误率 p_i 及其标准差 s_i 的变化
- 当错误率显著偏离历史最佳水平时，判定发生概念漂移

### 算法步骤
1. **错误率计算**: p_i = 错误次数 / 总预测次数
2. **标准差计算**: s_i = sqrt(p_i * (1 - p_i) / i)
3. **历史最佳记录**: 维护历史最低错误率 p_min 及其对应标准差 s_min
4. **阈值判断**:
   - 警告阈值: p_i + s_i >= p_min + 2 * s_min
   - 漂移阈值: p_i + s_i >= p_min + 3 * s_min
5. **状态管理**: 检测到漂移后重置统计信息

### 算法特点
- **无参数**: 不需要手动设置阈值参数
- **自适应**: 基于历史最佳性能动态调整检测阈值
- **快速响应**: 能够快速检测到突发性概念漂移
- **统计基础**: 基于统计学原理，具有理论保证

## 扩展说明

项目设计具有良好的可扩展性：

1. **添加新的漂移检测器**: 在 `detectors/` 目录下创建新的检测器类，继承 `river.base.DriftDetector`
2. **添加新的数据集**: 在 `data/` 目录下添加新的数据生成函数
3. **添加新的模型**: 在 `models/` 目录下添加新的模型创建函数
4. **自定义评估指标**: 扩展 `Evaluator` 类以记录更多指标

## 注意事项

- 项目使用 River 0.19.0 版本，API可能与其他版本有所不同
- ADWIN检测器对数值变化敏感，适合检测统计特性的变化
- 实验结果会保存在 `results/` 目录下，确保有足够的磁盘空间

## 许可证

本项目仅供学习和研究使用。
