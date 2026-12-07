from pyspark import SparkContext

sc = SparkContext.getOrCreate()
sc.setLogLevel("WARN")

lines1 = sc.textFile("file:///home/lys/lab4/customer_profile.csv")
lines1 = lines1.filter(lambda x: not x.startswith("CUST_ID"))
lines1 = lines1.filter(lambda x: not x.startswith("\ufeffCUST_ID"))
data1 = lines1.map(lambda x: x.split(","))

lines2 = sc.textFile("file:///home/lys/lab4/customer_finance.csv")
lines2 = lines2.filter(lambda x: not x.startswith("CUST_ID"))
lines2 = lines2.filter(lambda x: not x.startswith("\ufeffCUST_ID"))
data2 = lines2.map(lambda x: x.split(","))

p = data1.map(lambda x: (x[0], x[1:]))
f = data2.map(lambda x: (x[0], x[1:]))

data = p.join(f)
data = data.map(lambda x: [x[0]] + x[1][0] + x[1][1])

print("字段数:", data.map(lambda x: len(x)).distinct().collect())

data.map(lambda x: ",".join(x)).coalesce(1).saveAsTextFile("file:///home/lys/lab4/output/result1_1")
print("result1_1 done")

def to_float(x):
    try:
        return float(x)
    except:
        return 0.0

org = data.map(lambda x: (x[1], (1, to_float(x[10]), to_float(x[12]), 1 if x[4] == "1" else 0)))
org = org.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]))
org = org.map(lambda x: x[0] + " " + str(x[1][0]) + ", " + str(round(x[1][1], 2)) + ", " + str(round(x[1][2], 2)) + ", " + str(x[1][3]))
org.coalesce(1).saveAsTextFile("file:///home/lys/lab4/output/result1_2")
print("result1_2 done")

def is_active(x):
    if to_float(x[18]) + to_float(x[20]) >= 1 and to_float(x[6]) >= 2:
        return 1
    return 0

act = data.map(lambda x: (x[1], (is_active(x), 1)))
act = act.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
act = act.map(lambda x: (x[0], x[1][0], x[1][1], x[1][0] * 100.0 / x[1][1]))
act = act.sortBy(lambda x: x[3], ascending=False)
act = act.map(lambda x: x[0] + " " + str(x[1]) + " " + str(x[2]) + " " + format(x[3], ".2f") + "%")
act.coalesce(1).saveAsTextFile("file:///home/lys/lab4/output/result1_3")
print("result1_3 done")

sc.stop()
