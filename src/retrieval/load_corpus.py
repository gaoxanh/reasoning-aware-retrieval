from pyspark.sql import SparkSession

PROCESSED_PATH = "hdfs://localhost:9000/IE212/dataset/processed/track2"

def load_corpus():
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("IE212_Load_Retrieval_Corpus")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet(PROCESSED_PATH)

    corpus = df.select("doc_id", "content", "domain").collect()

    documents = [
        {
            "doc_id": row["doc_id"],
            "content": row["content"],
            "domain": row["domain"]
        }
        for row in corpus
    ]

    spark.stop()

    return documents

if __name__ == "__main__":
    docs = load_corpus()

    print("Total documents:", len(docs))
    print("Sample document:")
    print(docs[0]["doc_id"])
    print(docs[0]["domain"])
    print(docs[0]["content"][:500])