import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Validate the command-line arguments
if len(sys.argv) != 4:
    print("The command should be: spark-submit spark.py <dataframe|sql_api> <default|broadcast|merge|shuffle_hash|shuffle_replicate_nl> <on|off>")
    sys.exit(1)

if sys.argv[1] not in ("dataframe", "sql_api"):
    print("The command should be: spark-submit spark.py <dataframe|sql_api> <default|broadcast|merge|shuffle_hash|shuffle_replicate_nl> <on|off>")
    sys.exit(1)

if sys.argv[2] not in ("default", "broadcast", "merge", "shuffle_hash", "shuffle_replicate_nl"):
    print("The command should be: spark-submit spark.py <dataframe|sql_api> <default|broadcast|merge|shuffle_hash|shuffle_replicate_nl> <on|off>")
    sys.exit(1)

if sys.argv[3] not in ("on", "off"):
    print("The command should be: spark-submit spark.py <dataframe|sql_api> <default|broadcast|merge|shuffle_hash|shuffle_replicate_nl> <on|off>")
    sys.exit(1)

MODE = sys.argv[1]
JOIN_STRATEGY = sys.argv[2]
AQE = sys.argv[3]


# Initialize Spark Session
spark = (
    SparkSession.builder
    .appName(f"Benchmark_User_Registration_Year_{MODE}_{JOIN_STRATEGY}_AQE_{AQE}")
    .config("spark.sql.adaptive.enabled", "true" if AQE == "on" else "false")
    .getOrCreate()
)

sc = spark.sparkContext
sc.setLogLevel("WARN")

# Display Spark configuration
print("Spark version:", spark.version)
print("Master:", sc.master)
print("Default parallelism:", sc.defaultParallelism)
print("Shuffle partitions:", spark.conf.get("spark.sql.shuffle.partitions"))
print("AQE enabled:", spark.conf.get("spark.sql.adaptive.enabled"))
print("API:", MODE)
print("Join strategy:", JOIN_STRATEGY)

# Paths to the Yelp Parquet datasets
PARQUET_YELP_BUSINESS_PATH = 'hdfs:///advdb/parquet/yelp_business'
PARQUET_YELP_REVIEW_PATH = 'hdfs:///advdb/parquet/yelp_review'
PARQUET_YELP_USER_PATH = 'hdfs:///advdb/parquet/yelp_user'

# Read the Yelp datasets from Parquet
df_business = spark.read.parquet(PARQUET_YELP_BUSINESS_PATH)
df_review = spark.read.parquet(PARQUET_YELP_REVIEW_PATH)
df_user = spark.read.parquet(PARQUET_YELP_USER_PATH)

# Prepare user data
def prepare_users(df_user):

    return (
        df_user
        .select(
            "user_id",
            F.year("yelping_since").alias("registration_year"),
            F.expr("""
                transform(
                    split(coalesce(elite, ''), ','),
                    x -> CASE
                        WHEN trim(x) = '20' THEN '2020'
                        ELSE trim(x)
                    END
               )
            """).alias("elite_years")
        )
    )

# Prepare review data
def prepare_reviews(df_review):

    return (
        df_review
        .select(
            "user_id",
            "business_id",
            F.col("stars").alias("review_stars"),
            F.col("year").cast("string").alias("review_year")
        )
    )

# Prepare business data
def prepare_businesses(df_business):

    return (
        df_business
        .select(
            "business_id",
            F.col("stars").alias("business_stars")
        )
    )

# Join reviews with users using the selected join strategy
def join_reviews_users(reviews, users):

    # Apply the selected join hint to the user DataFrame
    if JOIN_STRATEGY == "broadcast":
        users = users.hint("BROADCAST")

    elif JOIN_STRATEGY == "merge":
        users = users.hint("MERGE")

    elif JOIN_STRATEGY == "shuffle_hash":
        users = users.hint("SHUFFLE_HASH")

    elif JOIN_STRATEGY == "shuffle_replicate_nl":
        users = users.hint("SHUFFLE_REPLICATE_NL")

    # With the default strategy, no hint is applied
    return reviews.join(
        users,
        on="user_id",
        how="inner"
    )

# Build Query 3 using the DataFrame API
def build_df_query(df_business, df_review, df_user):

    # Prepare the required datasets
    users = prepare_users(df_user)
    reviews = prepare_reviews(df_review)
    businesses = prepare_businesses(df_business)

    # Join reviews with users using the selected strategy
    df_review_user = join_reviews_users(reviews, users)

    # Join with businesses to obtain business ratings
    df_joined = df_review_user.join(
        businesses,
        on="business_id",
        how="left"
    )
    # Calculate review strictness and elite status
    df_joined = (
        df_joined
        .withColumn(
            "strictness",
            F.col("review_stars") - F.col("business_stars")
        )
        .withColumn(
            "is_elite_review",
            F.when(
                F.expr("array_contains(elite_years, review_year)"),
                1
            ).otherwise(0)
        )
    )
    # Calculate review statistics per registration year
    df_review_stats = (
        df_joined
        .groupBy("registration_year")
        .agg(
            F.count("*").alias("review_count"),
            F.avg("review_stars").alias("avg_stars"),
            F.avg("strictness").alias("avg_strictness"),
            (
                F.sum("is_elite_review") / F.count("*") * 100
            ).alias("elite_review_percentage")
        )
    )

    # Find users without any reviews using a left anti join
    df_users_without_reviews = users.join(
        reviews.select("user_id"),
        on="user_id",
        how="left_anti"
    )

    # Count users without reviews per registration year
    df_no_review_stats = (
        df_users_without_reviews
        .groupBy("registration_year")
        .agg(
            F.count("*").alias("users_without_reviews")
        )
    )

    # Combine review statistics with users without reviews
    df_final = df_review_stats.join(
        df_no_review_stats,
        on="registration_year",
        how="full_outer"
    )


    # Replace missing count values with zero
    df_final = df_final.fillna(
        0,
        subset=["review_count", "users_without_reviews"]
    )

    # Format and sort the final results
    return (
        df_final
        .select(
            "registration_year",
            "review_count",
            F.round("avg_stars", 2).alias("avg_stars"),
            F.round("avg_strictness", 2).alias("avg_strictness"),
            F.round("elite_review_percentage", 2).alias("elite_review_percentage"),
            "users_without_reviews"
        )
        .orderBy("registration_year")
    )


# Build Query 3 using the SQL API
def build_sql_query(spark, df_business, df_review, df_user):

    # Register temporary SQL views
    df_business.createOrReplaceTempView("business")
    df_review.createOrReplaceTempView("review")
    df_user.createOrReplaceTempView("user")

    # Define the SQL join hint
    if JOIN_STRATEGY == "default":
        join_hint = ""
    else:
        join_hint = f"/*+ {JOIN_STRATEGY.upper()}(u) */"

    # Define the SQL query
    sql_query = f"""
        WITH users_prepared AS (
            SELECT
                user_id,
                YEAR(yelping_since) AS registration_year,
                TRANSFORM(
                    SPLIT(COALESCE(elite, ''), ','),
                    x -> CASE
                        WHEN TRIM(x) = '20' THEN '2020'
                        ELSE TRIM(x)
                    END
                ) AS elite_years
            FROM user
        ),

        reviews_prepared AS (
            SELECT
                user_id,
                business_id,
                stars AS review_stars,
                CAST(year AS STRING) AS review_year
            FROM review
        ),

        businesses_prepared AS (
            SELECT
                business_id,
                stars AS business_stars
            FROM business
        ),
        review_user AS (
            SELECT {join_hint}
                r.user_id,
                r.business_id,
                r.review_stars,
                r.review_year,
                u.registration_year,
                u.elite_years
            FROM reviews_prepared r
            INNER JOIN users_prepared u
                ON r.user_id = u.user_id
        ),

        joined_data AS (
            SELECT
                ru.registration_year,
                ru.review_stars,
                ru.review_stars - b.business_stars AS strictness,
                CASE
                    WHEN ARRAY_CONTAINS(ru.elite_years, ru.review_year)
                    THEN 1
                    ELSE 0
                END AS is_elite_review
            FROM review_user ru
            LEFT JOIN businesses_prepared b
                ON ru.business_id = b.business_id
        ),
        review_stats AS (
            SELECT
                registration_year,
                COUNT(*) AS review_count,
                AVG(review_stars) AS avg_stars,
                AVG(strictness) AS avg_strictness,
                SUM(is_elite_review) / COUNT(*) * 100
                    AS elite_review_percentage
            FROM joined_data
            GROUP BY registration_year
        ),
        users_without_reviews AS (
            SELECT
                u.registration_year
            FROM users_prepared u
            LEFT ANTI JOIN reviews_prepared r
                ON u.user_id = r.user_id
        ),

        no_review_stats AS (
            SELECT
                registration_year,
                COUNT(*) AS users_without_reviews
            FROM users_without_reviews
            GROUP BY registration_year
        )
        SELECT
            COALESCE(rs.registration_year, ns.registration_year)
                AS registration_year,
            COALESCE(rs.review_count, 0) AS review_count,
            ROUND(rs.avg_stars, 2) AS avg_stars,
            ROUND(rs.avg_strictness, 2) AS avg_strictness,
            ROUND(rs.elite_review_percentage, 2)
                AS elite_review_percentage,
            COALESCE(ns.users_without_reviews, 0)
                AS users_without_reviews
        FROM review_stats rs
        FULL OUTER JOIN no_review_stats ns
            ON rs.registration_year = ns.registration_year
                ORDER BY registration_year
    """

    # Return the SQL query result
    return spark.sql(sql_query)


# Select the API implementation
if MODE == "dataframe":
    df_query = build_df_query(df_business, df_review, df_user)
else:
    df_query = build_sql_query(spark, df_business, df_review, df_user)

# Skip full execution for SHUFFLE_REPLICATE_NL
if JOIN_STRATEGY == "shuffle_replicate_nl":
    print("\nExplain-only mode for SHUFFLE_REPLICATE_NL.")
    print("\n===== INITIAL EXECUTION PLAN =====")
    df_query.explain(mode="formatted")
    spark.stop()
    sys.exit(0)

# Measure query execution time
t0 = time.perf_counter()
results = df_query.collect()
elapsed = time.perf_counter() - t0

# Display query results
print("\n===== QUERY RESULTS =====")

spark.createDataFrame(
    results,
    schema=df_query.schema
).show(n=len(results), truncate=False)

# Display the final physical execution plan
print("\n===== FINAL EXECUTION PLAN =====")
df_query.explain(mode="formatted")

# Display query execution time
print(f"\nExecution time: {elapsed:.4f} seconds")

# Stop Spark Session
spark.stop()


