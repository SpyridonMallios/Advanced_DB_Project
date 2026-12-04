import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# Choose the execution format using the appropriate argument
if len(sys.argv) < 3 or sys.argv[1] not in ("dataframe", "sql_api") or sys.argv[2] not in ("cache", "no_cache", "explain", "full_cache"):
    print("The command should be: spark-submit spark.py <dataframe|sql_api> <cache|no_cache|explain|full_cache>")
    sys.exit(1)
MODE = sys.argv[1]
OPTION = sys.argv[2]


spark = (
    SparkSession.builder
    .appName(f"Benchmark_Useful_Review_Stats_{MODE}")
    .getOrCreate()
)

sc = spark.sparkContext
sc.setLogLevel("WARN")


print('Spark version:', spark.version)
print('Master:', sc.master)
print('Default parallelism:', sc.defaultParallelism)
print('Shuffle partitions:', spark.conf.get('spark.sql.shuffle.partitions'))
print('AQE enabled:', spark.conf.get('spark.sql.adaptive.enabled'))


# The paths for the review data in Parquet format
PARQUET_YELP_REVIEW_PATH = 'hdfs:///advdb/parquet/yelp_review'

df_review = spark.read.parquet(PARQUET_YELP_REVIEW_PATH)


# Filter reviews from 2015 to 2021 with at least one useful vote
filtered_reviews = df_review.filter(
    (F.col("year").between(2015, 2021)) &
    (F.col("useful") >= 1)
)

# Calculate review text length and assign length categories
prepared_reviews = filtered_reviews \
    .withColumn("text_length", F.length("text")) \
    .withColumn(
        "length_category",
        F.when(F.col("text_length") < 250, "Short")
         .when(F.col("text_length") < 750, "Medium")
         .when(F.col("text_length") < 2000, "Long")
         .when(F.col("text_length") >= 2000, "Very Long")
    ) \
    .select("year", "stars", "useful", "length_category")


def query1a_dataframe(df):

    # Group reviews by text length category
    result = df.groupBy("length_category").agg(
        F.count("*").alias("review_count"),
        F.avg("stars").alias("avg_stars"),
        F.avg("useful").alias("avg_useful")
    )

    # Sort by average useful votes in descending order
    result = result.orderBy(F.desc("avg_useful"))

    return result


def query1b_dataframe(df):

    # Count reviews per year and text length category
    yearly_counts = df.groupBy(
        "year",
        "length_category"
    ).agg(
        F.count("*").alias("review_count")
    )

    # Define a window containing all categories of each year
    year_window = Window.partitionBy("year")

    # Calculate the total number of filtered reviews per year
    yearly_counts = yearly_counts.withColumn(
        "total_year_reviews", F.sum("review_count").over(year_window)
    )

    # Calculate the percentage of each category per year and sort the results per year and length category
    result = (
        yearly_counts
        .withColumn(
            "percentage", 100.0 * F.col("review_count") / F.col("total_year_reviews")
        )
        .select("year", "length_category", "percentage")
        .orderBy("year", "length_category")
    )

    return result


def query1a_sql(df):

    # Register the prepared DataFrame as a temporary SQL view
    df.createOrReplaceTempView("prepared_reviews")

    # Calculate statistics for each text length category
    result = spark.sql("""
        SELECT
            length_category,
            COUNT(*) AS review_count,
            AVG(stars) AS avg_stars,
            AVG(useful) AS avg_useful
        FROM prepared_reviews
        GROUP BY length_category
        ORDER BY avg_useful DESC
    """)

    return result


def query1b_sql(df):

    # Register the prepared DataFrame as a temporary SQL view
    df.createOrReplaceTempView("prepared_reviews")

    result = spark.sql("""
        WITH yearly_counts AS (
            SELECT
                year,
                length_category,
                COUNT(*) AS review_count
            FROM prepared_reviews
            GROUP BY year, length_category
        )
        SELECT
            year,
            length_category,
            100.0 * review_count / SUM(review_count) OVER (PARTITION BY year) AS percentage
        FROM yearly_counts
        ORDER BY year, length_category
    """)

    return result


def prepare_reviews_sql(df):

    # Register the original Parquet DataFrame as a SQL view
    df.createOrReplaceTempView("raw_reviews")

    result = spark.sql("""
        SELECT
            year,
            stars,
            useful,
            CASE
                WHEN LENGTH(text) < 250 THEN 'Short'
                WHEN LENGTH(text) < 750 THEN 'Medium'
                WHEN LENGTH(text) < 2000 THEN 'Long'
                WHEN LENGTH(text) >= 2000 THEN 'Very Long'
            END AS length_category
        FROM raw_reviews
        WHERE year BETWEEN 2015 AND 2021
          AND useful >= 1
    """)

    return result


def explain_queries(df_prepared, sql_prepared):

    # Display the execution plan of Query 1(a) - DataFrame API
    print("\n===== QUERY 1(a) - DATAFRAME PLAN =====")
    query1a_dataframe(df_prepared).explain(mode="formatted")

    # Display the execution plan of Query 1(b) - DataFrame API
    print("\n===== QUERY 1(b) - DATAFRAME PLAN =====")
    query1b_dataframe(df_prepared).explain(mode="formatted")

    # Display the execution plan of Query 1(a) - SQL API
    print("\n===== QUERY 1(a) - SQL PLAN =====")
    query1a_sql(sql_prepared).explain(mode="formatted")

    # Display the execution plan of Query 1(b) - SQL API
    print("\n===== QUERY 1(b) - SQL PLAN =====")
    query1b_sql(sql_prepared).explain(mode="formatted")


# Count the time it takes to execute a specific Spark job
def measure_execution(df_result, label):

    # Execute the complete query and collect the final results
    t0 = time.perf_counter()
    results = df_result.collect()
    elapsed = time.perf_counter() - t0

    # Display execution time
    print(f"\n{label}")
    print(f">>> [{MODE}] Execution time: {elapsed:.4f} seconds <<<\n")

    # Display results outside the measured time
    print(f"\n=== Query results ({MODE}) ===")
    spark.createDataFrame(results, schema=df_result.schema).show(n=len(results), truncate=False)

    return elapsed


def run_without_cache(df):

    # Remove any previously cached SQL tables and DataFrames
    spark.catalog.clearCache()

    print(f"\n===== {MODE} - WITHOUT CACHE =====")

    # Select the appropriate API implementation
    if MODE == "dataframe":
        result_a = query1a_dataframe(df)
        result_b = query1b_dataframe(df)
    elif MODE == "sql_api":
        result_a = query1a_sql(df)
        result_b = query1b_sql(df)

    # Execute the Queries in sequential order
    time_a = measure_execution(result_a, "Without Cache")
    time_b = measure_execution(result_b, "Without Cache")

    # Calculate the combined execution time
    total_time = time_a + time_b

    print("\n===== TIMING SUMMARY =====")
    print(f"Query 1(a): {time_a:.4f} seconds")
    print(f"Query 1(b): {time_b:.4f} seconds")
    print(f"Total time: {total_time:.4f} seconds")


    return time_a, time_b, total_time


def run_with_cache(df):

    # Remove any previously cached data
    spark.catalog.clearCache()

    print(f"\n===== {MODE} - WITH CACHE =====")

    # Cache the filtered and prepared reviews
    cached_reviews = df.cache()

    # Select the appropriate API implementation
    if MODE == "dataframe":
        result_a = query1a_dataframe(cached_reviews)
        result_b = query1b_dataframe(cached_reviews)

    elif MODE == "sql_api":
        result_a = query1a_sql(cached_reviews)
        result_b = query1b_sql(cached_reviews)

    # Execute the Queries in sequential order
    time_a = measure_execution(result_a, "With Cache")
    time_b = measure_execution(result_b, "With Cache")

    # Calculate the combined execution time
    total_time = time_a + time_b

    print("\n===== TIMING SUMMARY =====")
    print(f"Query 1(a): {time_a:.4f} seconds")
    print(f"Query 1(b): {time_b:.4f} seconds")
    print(f"Total time: {total_time:.4f} seconds")

    # Display the execution plan using cached data
    print("\n===== CACHED EXECUTION PLAN =====")
    result_b.explain(mode="formatted")

    # Display the storage level of the cached DataFrame
    print("\n===== CACHE STORAGE LEVEL =====")
    print(cached_reviews.storageLevel)

    return time_a, time_b, total_time



def cache_full_reviews(df):

    # Remove any previously cached data
    spark.catalog.clearCache()

    print("\n===== FULL REVIEWS CACHE EXPERIMENT =====")

    # Display all columns of the original dataset
    print("Columns included in cache:")
    print(df.columns)

    # Cache the entire reviews dataset, including text
    full_cached_reviews = df.cache()

    try:

        # Start wall-clock timer
        t0 = time.perf_counter()

        # Materialize the entire cached dataset without collecting millions of rows to the driver
        full_cached_reviews.write.format("noop").mode("overwrite").save()
        elapsed = time.perf_counter() - t0

        print("\nFull dataset cache completed.")
        print(f"Execution time: {elapsed:.4f} seconds")

        # Display the configured storage level
        print("\nStorage level:")
        print(full_cached_reviews.storageLevel)

        # Display the execution plan
        print("\n===== FULL CACHE EXECUTION PLAN =====")
        full_cached_reviews.explain(mode="formatted")

    except Exception as error:

        # Report any execution or memory-related failure
        print("\n===== FULL CACHE EXPERIMENT FAILED =====")
        print(type(error).__name__)
        print(str(error))

        raise


# Display the schema of the original Parquet dataset
print("\n===== REVIEWS SCHEMA =====")
df_review.printSchema()


# Select the requested experiment
if OPTION == "explain":

    # Prepare data using SQL API
    sql_prepared = prepare_reviews_sql(df_review)

    # Display execution plans for both APIs
    explain_queries(prepared_reviews, sql_prepared)


if OPTION in ["no_cache", "cache", "full_cache"]:

    # Select the appropriate data preparation method
    if MODE == "dataframe":
        selected_reviews = prepared_reviews
    elif MODE == "sql_api":
        selected_reviews = prepare_reviews_sql(df_review)

    # Choose to run with or without cache
    if OPTION == "no_cache":
        run_without_cache(selected_reviews)
    elif OPTION == "cache":
        run_with_cache(selected_reviews)
    elif OPTION == "full_cache":
        cache_full_reviews(df_review)


spark.stop()