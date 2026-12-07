# 实验4：Spark编程 实验报告

## 一、 环境说明
- 操作系统：Ubuntu 22.04 (虚拟机)
- Spark版本：3.5.10
- Python版本：3.10.12
- Java版本：OpenJDK 1.8.0_514
- *注：本实验使用 PySpark (Python) 实现，代码无需编译打包，`spark-submit` 可直接运行，因此无需提供 jar 包。*

## 二、 目录结构

```text
lab4/
├── src/                    # 实验代码
│   ├── task1_rdd.py        # 任务1：RDD编程
│   ├── task2_sql.py        # 任务2：Spark SQL编程
│   ├── task3_ml.py         # 任务3：Spark ML编程
│   ├── task3_compare.py    # 改进实验：类别不平衡加权对比
│   └── plot_curve.py       # 附加：本地画 ROC 与 PR 曲线图
├── output/                 # 任务结果 txt 文件
│   ├── result1_1.txt
│   ├── result1_2.txt
│   ├── result1_3.txt
│   ├── result2_1.txt
│   ├── result2_2.txt
│   ├── result2_3.txt
│   └── result3_1.txt
├── pictures/               # 实验运行截图与评估图表
│   ├── 任务一成功截图.png ...
│   ├── roc_auc.png
│   └── pr_auc.png
├── target/                 # PySpark无需打jar包，留空
└── README.md               # 实验报告
```

## 三、 任务实现与结果

### 任务1：Spark RDD编程
**设计思路**：
1. 读取两个CSV文件，过滤表头，将数据以 `CUST_ID` 为 key 进行 `join` 合并，校验合并后为 21 个字段。
2. 针对机构、资产、逾期数进行 `reduceByKey` 聚合统计（result1_2）。
3. 根据 `DR_CNT+CR_CNT >= 1` 和 `CUST_PRODUCT_CNT >= 2` 条件，计算各机构活跃客户数及占比，并按活跃占比降序排列（result1_3）。

**运行结果**：

*1. 运行成功截图：*
![任务一成功截图](pictures/任务一成功截图.png)

*2. 结果文件内容：*
![任务一结果](pictures/任务一结果.png)

### 任务2：Spark SQL编程
**设计思路**：
1. 使用 `spark.read.csv` 自动推断表头合并数据，注册临时视图 `df`。
2. 编写 SQL 语句：使用 `GROUP BY`、`HAVING`、`ORDER BY` 和 `LIMIT` 计算机构户均资产 Top10（限制客户数 >= 100）。
3. 使用窗口函数 `ROW_NUMBER() OVER(PARTITION BY IDF_TYP_CD ORDER BY CUST_AUM DESC)` 计算各证件类型的 AUM 前三名。
4. 利用 `CASE WHEN` 按产品数进行五档划分，计算各档的客户数、坏客户率、户均 AUM 与户均账户流失率。

**运行结果**：

*1. 运行成功截图：*
![任务二成功截图](pictures/任务二成功截图.png)

*2. 结果文件内容：*
![任务二结果](pictures/任务二结果.png)

### 任务3：Spark ML编程
**设计思路**：
1. **数据处理**：剔除全为0的常量列 `CUST_TENURE_MONTHS`，剔除冗余列 `CUST_ASSET_AMT`，保留 `CUST_AUM`。
2. **特征工程**：类别变量使用 `StringIndexer` 和 `OneHotEncoder`，数值变量直接合并进特征向量，使用 `StandardScaler` 标准化。
3. **样本均衡**：正负样本极度不平衡（正样本 4884，负样本 280401，比例约 1:57），计算 `neg/pos` 作为正样本的权重，在逻辑回归中引入 `weightCol` 以解决类别不平衡问题。
4. **模型训练**：按 7:3 划分训练集和测试集，设置 `randomSeed=42` 保证结果可复现。使用 Spark MLlib 的 `LogisticRegression` 进行训练。

**模型评估结果**：
- **randomSeed**：42
- **ROC-AUC**：0.7786
- **PR-AUC**：0.0544
- **混淆矩阵**：TP=1157, TN=55248, FP=28749, FN=347
- **Precision**：3.87%
- **Recall**：76.93%

**评估图表**：

*ROC 曲线图：*
![ROC_AUC](pictures/roc_auc.png)

*PR 曲线图：*
![PR_AUC](pictures/pr_auc.png)

**运行截图**：

*1. Web UI 截图：*
![任务三web截图](pictures/任务三web截图.png)

*2. 运行成功截图（含指标）：*
![任务三成功截图](pictures/任务三成功截图.png)

*3. 预测结果文件内容：*
![任务三结果](pictures/任务三结果.png)

## 四、 改进实验与分析

在任务3中，我发现数据存在极度严重的类别不平衡现象。为了验证不平衡处理的重要性，我设计了对比实验（`task3_compare.py`），分别训练了“不加权”和“基于比例加权”的逻辑回归模型：

基于测试集（85501条数据），详细指标对比结果如下：

**1. 不加权逻辑回归（Baseline）**
- **Accuracy（准确率）**：98.24%
- **Precision（精确率）**：0.0%
- **Recall（召回率）**：0.0%
- **F1-Score**：0.0
- **分析**：这里出现了一个经典的“准确率悖论”。由于坏客户（正样本）太少，模型为了追求整体准确率，选择把所有样本都预测为好客户。这导致准确率高达 98.24%，但召回率和 F1 分数直接归零，模型完全丧失了风险识别能力。

**2. 基于比例加权的逻辑回归（改进版）**
- **Accuracy（准确率）**：65.97%
- **Precision（精确率）**：3.87%
- **Recall（召回率）**：76.93%
- **F1-Score**：7.37%
- **分析**：通过赋予坏客户约 57 倍的权重，模型的 Recall 从 0 飙升到了 76.93%。虽然整体 Accuracy 下降到了 65.97%，且 Precision 较低，但这完全符合金融风控初筛“宁可错杀，不可漏放”的业务逻辑。我们在初筛阶段允许产生一定量的误报（FP），只要能在后续通过人工或二次策略排除即可，关键是千万不能漏掉坏客户（FN）。

*对比实验运行截图：*
![对比实验](pictures/对比实验.png)

**进一步改进建议**：
未来可以尝试引入基于树的随机森林（Random Forest）或 XGBoost 等集成模型，配合欠采样或 SMOTE 过采样技术，寻找召回率和精确率之间更好的平衡点。