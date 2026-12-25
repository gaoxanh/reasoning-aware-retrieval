import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    trim,
    length,
    input_file_name,
    regexp_extract
)

# Start timer
start_time = time.time()

# Create Spark session
spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("IE212_Raw_Validation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Read raw data from HDFS
input_path = "hdfs://localhost:9000/IE212/dataset/raw/track2/*/documents.jsonl"

df = spark.read.json(input_path)

# Extract domain from HDFS file path
df = df.withColumn(
    "domain",
    regexp_extract(input_file_name(), r"/track2/([^/]+)/", 1)
)

# Basic statistics
total_records = df.count()

null_doc_id = df.filter(col("doc_id").isNull()).count()

null_content = df.filter(col("content").isNull()).count()

empty_content = df.filter(
    col("content").isNotNull() &
    (length(trim(col("content"))) == 0)
).count()

duplicate_doc_ids = (
    df.groupBy("doc_id")
    .count()
    .filter(col("count") > 1)
    .count()
)

# Domain statistics
domain_stats = (
    df.groupBy("domain")
    .count()
    .orderBy("domain")
)

# Display results
print("\n========== RAW DATA VALIDATION ==========")
print("Total records:", total_records)
print("Null doc_id:", null_doc_id)
print("Null content:", null_content)
print("Empty content:", empty_content)
print("Duplicate doc_id groups:", duplicate_doc_ids)

print("\n========== DOMAIN STATISTICS ==========")
domain_stats.show(20, truncate=False)

print("\n========== EXECUTION ==========")
elapsed_time = time.time() - start_time
print(f"Execution time: {elapsed_time:.2f} seconds")

spark.stop()