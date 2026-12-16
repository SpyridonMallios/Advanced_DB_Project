import sys
import time
from pyspark.sql import SparkSession

# Validate command-line arguments
if len(sys.argv) != 2:
    print(
        "Usage: spark-submit restaurant_nearest_neighbors_query.py "
        "<without_nearest|with_nearest>"
    )
    sys.exit(1)

MODE = sys.argv[1]

# Validate implementation selection
if MODE not in ("without_nearest", "with_nearest"):
    print("Invalid implementation selection")
    sys.exit(1)

# Initialize Spark Session
spark = (
    SparkSession.builder
    .appName(f"Benchmark_Restaurant_Nearest_Neighbors_{MODE}")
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
print("Implementation:", MODE)

# Path to the Yelp business Parquet dataset
PARQUET_YELP_BUSINESS_PATH = 'hdfs:///advdb/parquet/yelp_business'

# Read the Yelp business dataset from Parquet
df_business = spark.read.parquet(PARQUET_YELP_BUSINESS_PATH)

# Register a temporary SQL view
df_business.createOrReplaceTempView("business")

# Select open restaurants in Pennsylvania
def prepare_restaurants(spark):

    sql_query = """
        SELECT
            business_id,
            postal_code,
            latitude,
            longitude,
            stars
        FROM business
        WHERE state = 'PA'
            AND is_open = 1
            AND categories LIKE '%Restaurants%'
    """

    return spark.sql(sql_query)


# Prepare the restaurant dataset
df_restaurants = prepare_restaurants(spark)

# Register a temporary SQL view for both implementations
df_restaurants.createOrReplaceTempView("restaurants")

# Earth radius in kilometers
EARTH_RADIUS_KM = 6371.0


# Build the Haversine distance SQL expression
def haversine_distance(alias1, alias2):

    return f"""
        2 * {EARTH_RADIUS_KM} * ASIN(
            SQRT(
                POW(SIN(RADIANS({alias2}.latitude - {alias1}.latitude) / 2), 2)
                + COS(RADIANS({alias1}.latitude))
                * COS(RADIANS({alias2}.latitude))
                * POW(SIN(RADIANS({alias2}.longitude - {alias1}.longitude) / 2), 2)   
            )
        )
    """

# Find the five nearest neighbors without NEAREST BY
def build_without_nearest_query(spark):

    distance = haversine_distance("r1", "r2")

    sql_query = f"""
        WITH restaurant_pairs AS (
            SELECT
                r1.business_id,
                r1.postal_code,
                r1.stars,
                r2.business_id AS neighbor_id,
                r2.stars AS neighbor_stars,
                {distance} AS distance_km
            FROM restaurants r1
            CROSS JOIN restaurants r2
            WHERE r1.business_id <> r2.business_id      
        ),

        ranked_neighbors AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY business_id
                    ORDER BY distance_km ASC, neighbor_id ASC
                ) AS neighbor_rank
            FROM restaurant_pairs
        )

        SELECT
            business_id,
            postal_code,
            stars,
            neighbor_id,
            neighbor_stars,
            distance_km
        FROM ranked_neighbors
        WHERE neighbor_rank <= 5
    """

    return spark.sql(sql_query)

# Find the five nearest neighbors using NEAREST BY
def build_with_nearest_query(spark):

    distance = haversine_distance("r1", "r2")

    sql_query = f"""
        WITH nearest_candidates AS (
            SELECT
                r1.business_id,
                r1.postal_code,
                r1.stars,
                r2.business_id AS neighbor_id,
                r2.stars AS neighbor_stars,
                {distance} AS distance_km
            FROM restaurants r1
            JOIN restaurants r2
            EXACT NEAREST 6 BY DISTANCE {distance}
        ),

        ranked_neighbors AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY business_id
                    ORDER BY distance_km ASC, neighbor_id ASC
                ) AS neighbor_rank
            FROM nearest_candidates
            WHERE business_id <> neighbor_id     
        )

        SELECT
            business_id,
            postal_code,
            stars,
            neighbor_id,
            neighbor_stars,
            distance_km
        FROM ranked_neighbors
        WHERE neighbor_rank <= 5
    """

    return spark.sql(sql_query)

# Calculate nearest neighbor statistics per restaurant
def build_restaurant_stats(spark, df_neighbors):

    # Register the nearest neighbor results
    df_neighbors.createOrReplaceTempView("nearest_neighbors")

    sql_query = """
        SELECT
            business_id,
            postal_code,
            stars,
            AVG(distance_km) AS avg_nn_distance_km,
            AVG(neighbor_stars) AS avg_nn_stars
        FROM nearest_neighbors
        GROUP BY
            business_id,
            postal_code,
            stars
    """

    return spark.sql(sql_query) 

# Calculate aggregated statistics per postal code
def build_postal_code_stats(spark, df_restaurant_stats):

    # Register restaurant-level statistics
    df_restaurant_stats.createOrReplaceTempView("restaurant_stats")

    sql_query = """
        SELECT
            postal_code,
            COUNT(*) AS restaurant_count,
            ROUND(AVG(avg_nn_distance_km), 3) AS avg_nn_distance_km,
            ROUND(AVG(stars), 2) AS avg_stars,
            ROUND(AVG(avg_nn_stars), 2) AS avg_nn_stars
        FROM restaurant_stats
        GROUP BY postal_code                          
        ORDER BY restaurant_count DESC
    """

    return spark.sql(sql_query)

# Calculate Pearson correlation between restaurant and neighbor ratings
def build_pearson_correlation(spark, df_restaurant_stats):

    # Register restaurant-level statistics
    df_restaurant_stats.createOrReplaceTempView("restaurant_stats")

    sql_query = """
        SELECT
            CORR(stars, avg_nn_stars) AS pearson_correlation                
        FROM restaurant_stats
    """

    return spark.sql(sql_query)

# Select the nearest neighbor implementation
if MODE == "without_nearest":
    df_neighbors = build_without_nearest_query(spark)
else:
    df_neighbors = build_with_nearest_query(spark)


# Calculate statistics per restaurant
df_restaurant_stats = build_restaurant_stats(
    spark,
    df_neighbors
)


# Calculate aggregated statistics per postal code
df_postal_code_stats = build_postal_code_stats(
    spark,
    df_restaurant_stats
)


# Calculate Pearson correlation
df_pearson = build_pearson_correlation(
    spark,
    df_restaurant_stats
)   

# Display the initial physical execution plans
print("\n===== INITIAL POSTAL CODE EXECUTION PLAN =====")
df_postal_code_stats.explain(mode="formatted")

print("\n===== INITIAL PEARSON EXECUTION PLAN =====")
df_pearson.explain(mode="formatted")


# Measure total query execution time
t0 = time.perf_counter()

postal_code_results = df_postal_code_stats.collect()
pearson_results = df_pearson.collect()

elapsed = time.perf_counter() - t0


# Display postal code statistics
print("\n===== POSTAL CODE RESULTS =====")

spark.createDataFrame(
    postal_code_results,
    schema=df_postal_code_stats.schema
).show(n=len(postal_code_results), truncate=False)


# Display Pearson correlation
print("\n===== PEARSON CORRELATION =====")

print(
    "Pearson correlation:",
    pearson_results[0]["pearson_correlation"]
)


# Display the final physical execution plans
print("\n===== FINAL POSTAL CODE EXECUTION PLAN =====")
df_postal_code_stats.explain(mode="formatted")

print("\n===== FINAL PEARSON EXECUTION PLAN =====")
df_pearson.explain(mode="formatted")


# Display total query execution time
print(f"\nExecution time: {elapsed:.4f} seconds")


# Stop Spark Session
spark.stop()