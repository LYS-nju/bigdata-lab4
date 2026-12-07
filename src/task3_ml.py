from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, concat_ws
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder.appName("task3").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

p = spark.read.option("header", "true").option("inferSchema", "true").csv("file:///home/lys/lab4/customer_profile.csv")
f = spark.read.option("header", "true").option("inferSchema", "true").csv("file:///home/lys/lab4/customer_finance.csv")

for c in p.columns:
    if c.startswith("\ufeff"):
        p = p.withColumnRenamed(c, c.replace("\ufeff", ""))
for c in f.columns:
    if c.startswith("\ufeff"):
        f = f.withColumnRenamed(c, c.replace("\ufeff", ""))

df = p.join(f, on="CUST_ID", how="inner")
df = df.drop("CUST_TENURE_MONTHS", "CUST_ASSET_AMT")
df = df.withColumn("label", col("bad_good").cast("double"))

num_cols = ["CUST_ACCOUNT_CNT", "CUST_PRODUCT_CNT", "CUST_ACCOUNT_OPEN_CNT", "CUST_ACCOUNT_LOST_CNT", "CUST_AUM", "CUST_DEBT_AMT", "CUST_SAVING_AMT", "CUST_FINA_AMT", "CUST_FOND_AMT", "CUST_NADEBT_AMT", "DR_AMT", "DR_CNT", "CR_AMT", "CR_CNT"]
cat_cols = ["OPEN_ORG_NUM", "IDF_TYP_CD", "GENDER"]

idx_list = []
for c in cat_cols:

enc_list = []
for c in cat_cols:


pos = df.filter(col("label") == 1).count()
neg = df.filter(col("label") == 0).count()
print("正样本:", pos, "负样本:", neg)

df = df.withColumn("weight", when(col("label") == 1, float(neg) / pos).otherwise(1.0))

lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight", maxIter=100, regParam=0.01)

pipe = Pipeline(stages=idx_list + enc_list + [assembler, scaler, lr])

train, test = df.randomSplit([0.7, 0.3], seed=42)
print("训练集:", train.count(), "测试集:", test.count())

model = pipe.fit(train)
pred = model.transform(test)

roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
prauc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
print("ROC-AUC:", roc.evaluate(pred))
print("PR-AUC:", prauc.evaluate(pred))

tp = pred.filter((col("label") == 1) & (col("prediction") == 1)).count()
tn = pred.filter((col("label") == 0) & (col("prediction") == 0)).count()
fp = pred.filter((col("label") == 0) & (col("prediction") == 1)).count()
fn = pred.filter((col("label") == 1) & (col("prediction") == 0)).count()
print("TP:", tp, "TN:", tn, "FP:", fp, "FN:", fn)

precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
print("Precision:", precision)
print("Recall:", recall)

# 修复了拼接方式：使用 concat_ws
out = pred.select(
    col("CUST_ID").cast("string").alias("a"), 
    col("prediction").cast("int").cast("string").alias("b"), 
    col("label").cast("int").cast("string").alias("c")
)
out = out.select(concat_ws(" ", col("a"), col("b"), col("c")).alias("line"))
out.write.mode("overwrite").text("file:///home/lys/lab4/output/result3_1")
print("result3_1 done")

spark.stop()
