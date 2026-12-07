from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder.appName("task3_compare").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

p = spark.read.option("header", "true").option("inferSchema", "true").csv("file:///home/lys/lab4/customer_profile.csv")
f = spark.read.option("header", "true").option("inferSchema", "true").csv("file:///home/lys/lab4/customer_finance.csv")

for c in p.columns:
    if c.startswith("\ufeff"): p = p.withColumnRenamed(c, c.replace("\ufeff", ""))
for c in f.columns:
    if c.startswith("\ufeff"): f = f.withColumnRenamed(c, c.replace("\ufeff", ""))

df = p.join(f, on="CUST_ID", how="inner")
df = df.drop("CUST_TENURE_MONTHS", "CUST_ASSET_AMT")
df = df.withColumn("label", col("bad_good").cast("double"))

num_cols = ["CUST_ACCOUNT_CNT", "CUST_PRODUCT_CNT", "CUST_ACCOUNT_OPEN_CNT", "CUST_ACCOUNT_LOST_CNT", "CUST_AUM", "CUST_DEBT_AMT", "CUST_SAVING_AMT", "CUST_FINA_AMT", "CUST_FOND_AMT", "CUST_NADEBT_AMT", "DR_AMT", "DR_CNT", "CR_AMT", "CR_CNT"]
cat_cols = ["OPEN_ORG_NUM", "IDF_TYP_CD", "GENDER"]

idx_list = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cat_cols]
enc_list = [OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_oh") for c in cat_cols]

all_input = num_cols + [c + "_oh" for c in cat_cols]
assembler = VectorAssembler(inputCols=all_input, outputCol="features_raw", handleInvalid="keep")
scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True)

pos = df.filter(col("label") == 1).count()
neg = df.filter(col("label") == 0).count()

# 计算权重列
df = df.withColumn("weight", when(col("label") == 1, float(neg) / pos).otherwise(1.0))

train, test = df.randomSplit([0.7, 0.3], seed=42)

# 公共的前置处理阶段
common_stages = idx_list + enc_list + [assembler, scaler]

# 1. 不加权模型
print("========== 开始训练：不加权逻辑回归 ==========")
lr_unweighted = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100, regParam=0.01)
pipe_unweighted = Pipeline(stages=common_stages + [lr_unweighted])
model_unweighted = pipe_unweighted.fit(train)
pred_unweighted = model_unweighted.transform(test)

roc_u = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
print("不加权 - ROC-AUC:", roc_u.evaluate(pred_unweighted))
tp_u = pred_unweighted.filter((col("label") == 1) & (col("prediction") == 1)).count()
fp_u = pred_unweighted.filter((col("label") == 0) & (col("prediction") == 1)).count()
fn_u = pred_unweighted.filter((col("label") == 1) & (col("prediction") == 0)).count()
prec_u = tp_u / (tp_u + fp_u) if (tp_u + fp_u) > 0 else 0.0
rec_u = tp_u / (tp_u + fn_u) if (tp_u + fn_u) > 0 else 0.0
print("不加权 - Precision:", prec_u)
print("不加权 - Recall:", rec_u)
print("不加权 - TP:", tp_u, "FP:", fp_u, "FN:", fn_u)


# 2. 加权模型
print("========== 开始训练：加权逻辑回归 ==========")
lr_weighted = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight", maxIter=100, regParam=0.01)
pipe_weighted = Pipeline(stages=common_stages + [lr_weighted])
model_weighted = pipe_weighted.fit(train)
pred_weighted = model_weighted.transform(test)

roc_w = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
print("加权 - ROC-AUC:", roc_w.evaluate(pred_weighted))
tp_w = pred_weighted.filter((col("label") == 1) & (col("prediction") == 1)).count()
fp_w = pred_weighted.filter((col("label") == 0) & (col("prediction") == 1)).count()
fn_w = pred_weighted.filter((col("label") == 1) & (col("prediction") == 0)).count()
prec_w = tp_w / (tp_w + fp_w) if (tp_w + fp_w) > 0 else 0.0
rec_w = tp_w / (tp_w + fn_w) if (tp_w + fn_w) > 0 else 0.0
print("加权 - Precision:", prec_w)
print("加权 - Recall:", rec_w)
print("加权 - TP:", tp_w, "FP:", fp_w, "FN:", fn_w)

spark.stop()
