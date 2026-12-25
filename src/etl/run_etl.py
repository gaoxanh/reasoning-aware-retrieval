import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, input_file_name, regexp_extract

# =========================
# CONFIG
# =========================
INPUT_PATH = "hdfs://localhost:9000/IE212/dataset/raw/track2/*/documents.jsonl"
OUTPUT_PATH = "hdfs://localhost:9000/IE212/dataset/processed/track2"

# =========================
# START
# =========================
start_time = time.time()

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("IE212_Track2_ETL")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# =========================
# READ RAW
# =========================
read_start = time.time()

df = spark.read.json(INPUT_PATH)

df = df.withColumn(
    "domain",
    regexp_extract(input_file_name(), r"/track2/([^/]+)/", 1)
)

read_time = time.time() - read_start

# =========================
# CONSERVATIVE CLEANING
# =========================
df_processed = df.select(
    col("doc_id"),
    trim(col("content")).alias("content"),
    col("domain")
)

# =========================
# CACHE + COUNT
# =========================
df_processed.cache()

total_records = df_processed.count()

# =========================
# WRITE PARQUET
# =========================
write_start = time.time()

df_processed.write \
    .mode("errorifexists") \
    .partitionBy("domain") \
    .parquet(OUTPUT_PATH)

write_time = time.time() - write_start

# =========================
# METRICS
# =========================
total_time = time.time() - start_time

print("\n========== ETL RESULT ==========")
print("Total records:", total_records)
print("Output:", OUTPUT_PATH)
print("Format: Parquet")
print("Partition: domain")
print(f"Read stage time: {read_time:.2f} seconds")
print(f"Write stage time: {write_time:.2f} seconds")
print(f"Total pipeline time: {total_time:.2f} seconds")
print(f"Throughput: {total_records / total_time:.2f} records/second")

print("\n========== PARTITIONS ==========")
df_processed.select("domain").distinct().orderBy("domain").show(20, truncate=False)

df_processed.unpersist()
spark.stop()