import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import types as T
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Choose the file format using the appropriate argument
if len(sys.argv) < 2 or sys.argv[1] not in ("dataframe", "sql_api"):
    print("The command should be: spark-submit spark.py <dataframe|sql_api>")
    sys.exit(1)
MODE = sys.argv[1]


spark = (
    SparkSession.builder
    .appName(f"Benchmark_State_Category_Average_Score_{MODE}")
    .getOrCreate()
)
sc = spark.sparkContext


print('Spark version:', spark.version)
print('Master:', sc.master)
print('Default parallelism:', sc.defaultParallelism)
print('Shuffle partitions:', spark.conf.get('spark.sql.shuffle.partitions'))
print('AQE enabled:', spark.conf.get('spark.sql.adaptive.enabled'))


# The paths for the business and review data in JSON and Parquet format
JSON_YELP_BUSINESS_PATH = 'hdfs:///advdb/raw/yelp_academic_dataset_business.json'
JSON_YELP_REVIEW_PATH = 'hdfs:///advdb/raw/yelp_academic_dataset_review.json'
PARQUET_YELP_BUSINESS_PATH = 'hdfs:///advdb/parquet/yelp_business'
PARQUET_YELP_REVIEW_PATH = 'hdfs:///advdb/parquet/yelp_review'

df_business = spark.read.parquet(PARQUET_YELP_BUSINESS_PATH)
df_review = spark.read.parquet(PARQUET_YELP_REVIEW_PATH)

def build_df_query(df_business, df_review):
    # Explode the comma-separated categories into individual rows
    df_business_exploded = (
        df_business
        .filter(F.col("state").isNotNull() & F.col("categories").isNotNull())
        .withColumn("category", F.explode(F.split(F.col("categories"), r",\s*")))
        .select("business_id", "state", "category")
        .distinct()
    )


    # Keep only states with at least 1.000 distinct businesses
    df_valid_states = (
        df_business
        .filter(F.col("state").isNotNull())
        .groupBy("state")
        .agg(F.countDistinct("business_id").alias("state_business_count"))
        .filter(F.col("state_business_count") >= 1000)
        .select("state")
    )
    df_business_filtered = df_business_exploded.join(df_valid_states, on="state", how="inner")


    # Join with the review data and select only the needed columns
    df_joined = df_business_filtered.join(
        df_review.select("business_id", F.col("stars").alias("review_stars")),
        on="business_id",
        how="inner"
    )


    # Filter categories with >= 500 businesses and find the average stars and number of 5 stars
    df_state_category_stats = (
        df_joined
        .groupBy("state", "category")
        .agg(
            F.countDistinct("business_id").alias("category_business_count"),
            F.count("*").alias("#"),
            F.round(F.avg("review_stars"), 2).alias("avg_stars"),
            F.round(
                (F.sum(F.when(F.col("review_stars") == 5.0, 1).otherwise(0)) / F.count("*")) * 100, 2
            ).alias("5 star %")
        )
        .filter(F.col("category_business_count") >= 500)
        .drop("category_business_count")
    )


    # Rank the top 3 categories per state by average review score
    window_spec = Window.partitionBy("state").orderBy(
        F.col("avg_stars").desc(),
        F.col("#").desc()
    )

    return (
        df_state_category_stats
        .withColumn("rank", F.row_number().over(window_spec))
        .filter(F.col("rank") <= 3)
        .orderBy("state", "rank")
        .drop("rank")
    )


def build_sql_query(spark, df_business, df_review):
    df_business.createOrReplaceTempView("business")
    df_review.createOrReplaceTempView("review")

    sql_query = """
    WITH valid_states AS (
        SELECT state
        FROM business
        WHERE state IS NOT NULL
        GROUP BY state
        HAVING COUNT(DISTINCT business_id) >= 1000
    ),
    business_exploded AS (
        SELECT DISTINCT
            b.business_id,
            b.state,
            EXPLODE(SPLIT(b.categories, ',\\\\s*')) AS category
        FROM business b
        INNER JOIN valid_states vs ON b.state = vs.state
        WHERE b.categories IS NOT NULL
    ),
    state_category_stats AS (
        SELECT
            be.state,
            be.category,
            COUNT(*) AS `#`,
            ROUND(AVG(r.stars), 2) AS avg_stars,
            ROUND(
                (SUM(CASE WHEN r.stars = 5.0 THEN 1 ELSE 0 END) / COUNT(*)) * 100, 2
            ) AS `5 star %`
        FROM business_exploded be
        INNER JOIN review r ON be.business_id = r.business_id
        GROUP BY be.state, be.category
        HAVING COUNT(DISTINCT be.business_id) >= 500
    ),
    ranked_categories AS (
        SELECT
            state,
            category,
            `#`,
            avg_stars,
            `5 star %`,
            ROW_NUMBER() OVER (
                PARTITION BY state
                ORDER BY avg_stars DESC, `#` DESC
            ) AS rank
        FROM state_category_stats
    )
    SELECT
        state,
        category,
        `#`,
        avg_stars,
        `5 star %`
    FROM ranked_categories
    WHERE rank <= 3
    ORDER BY state, rank
    """
    return spark.sql(sql_query)


# Build the query according to CLI argument
if MODE == "dataframe":
    df_query = build_df_query(df_business, df_review)
elif MODE =="sql_api":
    df_query = build_sql_query(spark, df_business, df_review)


# Count the time it takes for the Spark job to finish the collect() function
t0 = time.perf_counter()
results = df_query.collect()
elapsed = time.perf_counter() - t0


# Reconstruct small DataFrame from collected rows so .show() doesn't re-run the Spark job
print(f"\n=== Query results ({MODE}) ===")
spark.createDataFrame(results, schema=df_query.schema).show(truncate=False)


# Print the explanation of the Physical Plan and the execution time
print(f"\n=== Explain ({MODE}) ===")
df_query.explain(mode="formatted")
print(f"\n>>> [{MODE}] Execution time: {elapsed:.4f} seconds <<<\n")


spark.stop()
