from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, concat_ws, round

spark = SparkSession.builder.appName("task2").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

p = spark.read.option("header", "true").option("inferSchema", "true").csv("file:///home/lys/lab4/customer_profile.csv")
f = spark.read.option("header", "true").option("inferSchema", "true").csv("file:///home/lys/lab4/customer_finance.csv")

cols_p = p.columns
for c in cols_p:
    if c.startswith("\ufeff"):
        p = p.withColumnRenamed(c, c.replace("\ufeff", ""))

cols_f = f.columns
for c in cols_f:
    if c.startswith("\ufeff"):
        f = f.withColumnRenamed(c, c.replace("\ufeff", ""))

df = p.join(f, on="CUST_ID", how="inner")
df.createOrReplaceTempView("df")

r21 = spark.sql("""
SELECT OPEN_ORG_NUM, COUNT(*) AS cust_cnt, AVG(CUST_AUM) AS avg_aum
FROM df
GROUP BY OPEN_ORG_NUM
HAVING COUNT(*) >= 100
ORDER BY avg_aum DESC
LIMIT 10
""")
r21 = r21.select(concat_ws(" ", col("OPEN_ORG_NUM"), col("cust_cnt").cast("string"), round(col("avg_aum"), 2).cast("string")).alias("line"))
r21.write.mode("overwrite").text("file:///home/lys/lab4/output/result2_1")
print("result2_1 done")

r22 = spark.sql("""
SELECT IDF_TYP_CD, CUST_ID, CUST_AUM
FROM (
    SELECT IDF_TYP_CD, CUST_ID, CUST_AUM,
           ROW_NUMBER() OVER (PARTITION BY IDF_TYP_CD ORDER BY CUST_AUM DESC) AS rn
    FROM df
) t
WHERE rn <= 3
ORDER BY IDF_TYP_CD, rn
""")
r22 = r22.select(concat_ws(" ", col("IDF_TYP_CD"), col("CUST_ID").cast("string"), round(col("CUST_AUM"), 2).cast("string")).alias("line"))
r22.write.mode("overwrite").text("file:///home/lys/lab4/output/result2_2")
print("result2_2 done")

df2 = df.withColumn("bucket",
    when((col("CUST_PRODUCT_CNT") >= 0) & (col("CUST_PRODUCT_CNT") <= 1), "0~1")
    .when((col("CUST_PRODUCT_CNT") >= 2) & (col("CUST_PRODUCT_CNT") <= 3), "2~3")
    .when((col("CUST_PRODUCT_CNT") >= 4) & (col("CUST_PRODUCT_CNT") <= 5), "4~5")
    .when((col("CUST_PRODUCT_CNT") >= 6) & (col("CUST_PRODUCT_CNT") <= 8), "6~8")
    .when((col("CUST_PRODUCT_CNT") >= 9) & (col("CUST_PRODUCT_CNT") <= 16), "9~16")
)

df2 = df2.withColumn("order_num",
    when((col("CUST_PRODUCT_CNT") >= 0) & (col("CUST_PRODUCT_CNT") <= 1), 1)
    .when((col("CUST_PRODUCT_CNT") >= 2) & (col("CUST_PRODUCT_CNT") <= 3), 2)
    .when((col("CUST_PRODUCT_CNT") >= 4) & (col("CUST_PRODUCT_CNT") <= 5), 3)
    .when((col("CUST_PRODUCT_CNT") >= 6) & (col("CUST_PRODUCT_CNT") <= 8), 4)
    .when((col("CUST_PRODUCT_CNT") >= 9) & (col("CUST_PRODUCT_CNT") <= 16), 5)
)

df2 = df2.withColumn("lost_rate",
    when(col("CUST_ACCOUNT_OPEN_CNT") == 0, 0.0)
    .otherwise(col("CUST_ACCOUNT_LOST_CNT").cast("double") / col("CUST_ACCOUNT_OPEN_CNT"))
)

df2.createOrReplaceTempView("df2")

r23 = spark.sql("""
SELECT bucket, COUNT(*) AS cnt,
       AVG(CAST(bad_good AS DOUBLE)) * 100 AS bad_rate,
       AVG(CUST_AUM) AS avg_aum,
       AVG(lost_rate) * 100 AS avg_lost_rate,
       MIN(order_num) AS order_num
FROM df2
GROUP BY bucket
ORDER BY order_num
""")
r23 = r23.select(concat_ws(" ", col("bucket"), col("cnt").cast("string"), round(col("bad_rate"), 2).cast("string"), round(col("avg_aum"), 2).cast("string"), round(col("avg_lost_rate"), 2).cast("string")).alias("line"))
r23.write.mode("overwrite").text("file:///home/lys/lab4/output/result2_3")
print("result2_3 done")

spark.stop()
