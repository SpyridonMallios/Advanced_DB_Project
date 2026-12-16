import time
from pyspark.sql import SparkSession


# Initialize Spark Session
spark = (
    SparkSession.builder
    .appName("Benchmark_Restaurant_Income_Correlation")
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

# Paths to the Parquet datasets
PARQUET_YELP_BUSINESS_PATH = 'hdfs:///advdb/parquet/yelp_business'
PARQUET_YELP_REVIEW_PATH = 'hdfs:///advdb/parquet/yelp_review'
PARQUET_ACS_PATH = 'hdfs:///advdb/parquet/acs_zcta'


# Read the Parquet datasets
df_business = spark.read.parquet(PARQUET_YELP_BUSINESS_PATH)
df_review = spark.read.parquet(PARQUET_YELP_REVIEW_PATH)
df_acs = spark.read.parquet(PARQUET_ACS_PATH)


# Register temporary SQL views
df_business.createOrReplaceTempView("business")
df_review.createOrReplaceTempView("review")
df_acs.createOrReplaceTempView("acs")

# Select open restaurants
def prepare_restaurants(spark):

    sql_query = """
        SELECT
            business_id,
            postal_code,
            attributes,
            hours
        FROM business
        WHERE is_open = 1
            AND categories LIKE '%Restaurants%'
    """

    return spark.sql(sql_query)


# Prepare the restaurant dataset
df_restaurants = prepare_restaurants(spark)


# Register a temporary SQL view
df_restaurants.createOrReplaceTempView("restaurants")

# Clean and validate ACS data
def prepare_acs(spark):

    sql_query = """
        SELECT
            zcta,
            median_household_income,
            population
        FROM acs
        WHERE median_household_income >= 0
            AND population > 0
            AND zcta RLIKE '^[0-9]{5}$'
    """

    return spark.sql(sql_query)


# Prepare the valid ACS dataset
df_valid_acs = prepare_acs(spark)


# Register a temporary SQL view
df_valid_acs.createOrReplaceTempView("valid_acs")

# Calculate ACS data quality statistics
def build_acs_statistics(spark):

    sql_query = """
        SELECT
            COUNT(DISTINCT CASE
                WHEN median_household_income < 0
                    OR population < 0
                THEN zcta
            END) AS excluded_special_codes,

            COUNT(DISTINCT CASE
                WHEN population = 0
                THEN zcta
            END) AS zero_population_codes,

            COUNT(DISTINCT CASE
                WHEN median_household_income = 250001
                THEN zcta
            END) AS top_coded_income_codes

        FROM acs
    """

    return spark.sql(sql_query)

# Count businesses without a matching ACS ZCTA
def build_unmatched_business_statistics(spark):

    sql_query = """
        SELECT
            COUNT(*) AS unmatched_businesses
        FROM business b
        LEFT ANTI JOIN acs a
            ON b.postal_code = a.zcta
    """

    return spark.sql(sql_query)

    # Build data quality statistics
df_acs_statistics = build_acs_statistics(spark)

df_unmatched_business_statistics = (
    build_unmatched_business_statistics(spark)
)

# Select eligible postal codes
def build_eligible_postal_codes(spark):

    sql_query = """
        SELECT
            a.zcta,
            a.median_household_income,
            a.population,
            COUNT(*) AS restaurant_count
        FROM restaurants r
        INNER JOIN valid_acs a
            ON r.postal_code = a.zcta
        GROUP BY
            a.zcta,
            a.median_household_income,
            a.population
        HAVING COUNT(*) >= 20
    """

    return spark.sql(sql_query)


# Build the eligible postal code dataset
df_eligible_postal_codes = build_eligible_postal_codes(spark)


# Register a temporary SQL view
df_eligible_postal_codes.createOrReplaceTempView(
    "eligible_postal_codes"
)

# Calculate restaurant density per 1000 inhabitants
def build_restaurant_density(spark):

    sql_query = """
        SELECT
            zcta,
            median_household_income,
            population,
            restaurant_count,
            (restaurant_count * 1000.0) / population
                AS restaurant_density
        FROM eligible_postal_codes
    """

    return spark.sql(sql_query)


# Build restaurant density dataset
df_restaurant_density = build_restaurant_density(spark)


# Register a temporary SQL view
df_restaurant_density.createOrReplaceTempView(
    "restaurant_density"
)

# Calculate average restaurant price range per postal code
def build_average_price_range(spark):

    sql_query = """
        WITH restaurant_prices AS (
            SELECT
                e.zcta,
                TRY_VARIANT_GET(
                    r.attributes,
                    '$.RestaurantsPriceRange2',
                    'INT'
                ) AS price_range
            FROM restaurants r
            INNER JOIN eligible_postal_codes e
                ON r.postal_code = e.zcta
        )

        SELECT
            zcta,
            AVG(price_range) AS avg_price_range
        FROM restaurant_prices
        WHERE price_range BETWEEN 1 AND 4
        GROUP BY zcta
    """

    return spark.sql(sql_query)

# Build average restaurant price range dataset
df_average_price_range = build_average_price_range(spark)


# Register a temporary SQL view
df_average_price_range.createOrReplaceTempView(
    "average_price_range"
)

# Extract daily opening hours for each restaurant
def build_daily_opening_hours(spark):

    sql_query = """
        SELECT
            r.business_id,
            e.zcta,
            h.key AS day_of_week,
            TRY_VARIANT_GET(
                h.value,
                '$',
                'STRING'
            ) AS opening_hours
        FROM restaurants r
        INNER JOIN eligible_postal_codes e
            ON r.postal_code = e.zcta,
        LATERAL VARIANT_EXPLODE(r.hours) AS h
    """

    return spark.sql(sql_query)


# Build daily opening hours dataset
df_daily_opening_hours = build_daily_opening_hours(spark)


# Register a temporary SQL view
df_daily_opening_hours.createOrReplaceTempView(
    "daily_opening_hours"
)

# Convert opening and closing times into minutes
def build_opening_hours_minutes(spark):

    sql_query = """
        WITH parsed_hours AS (
            SELECT
                business_id,
                zcta,
                day_of_week,

                TRY_CAST(
                    SPLIT(SPLIT(opening_hours, '-')[0], ':')[0]
                    AS INT
                ) AS open_hour,

                TRY_CAST(
                    SPLIT(SPLIT(opening_hours, '-')[0], ':')[1]
                    AS INT
                ) AS open_minute,

                TRY_CAST(
                    SPLIT(SPLIT(opening_hours, '-')[1], ':')[0]
                    AS INT
                ) AS close_hour,

                TRY_CAST(
                    SPLIT(SPLIT(opening_hours, '-')[1], ':')[1]
                    AS INT
                ) AS close_minute

            FROM daily_opening_hours
            WHERE opening_hours RLIKE
                '^([01]?[0-9]|2[0-3]):[0-5]?[0-9]-([01]?[0-9]|2[0-3]):[0-5]?[0-9]$'
        )

        SELECT
            business_id,
            zcta,
            day_of_week,
            open_hour * 60 + open_minute AS open_minutes,
            close_hour * 60 + close_minute AS close_minutes
        FROM parsed_hours
    """

    return spark.sql(sql_query)


# Build opening hours in minutes dataset
df_opening_hours_minutes = build_opening_hours_minutes(spark)


# Register a temporary SQL view
df_opening_hours_minutes.createOrReplaceTempView(
    "opening_hours_minutes"
)

# Calculate daily operating duration in minutes
def build_daily_operating_duration(spark):

    sql_query = """
        SELECT
            business_id,
            zcta,
            day_of_week,

            CASE
                WHEN close_minutes > open_minutes
                    THEN close_minutes - open_minutes
                ELSE
                    1440 - open_minutes + close_minutes
            END AS daily_operating_minutes

        FROM opening_hours_minutes
    """

    return spark.sql(sql_query)


# Build daily operating duration dataset
df_daily_operating_duration = (
    build_daily_operating_duration(spark)
)


# Register a temporary SQL view
df_daily_operating_duration.createOrReplaceTempView(
    "daily_operating_duration"
)

# Calculate average weekly operating hours per postal code
def build_average_weekly_hours(spark):

    sql_query = """
        WITH restaurant_weekly_hours AS (
            SELECT
                business_id,
                zcta,
                SUM(daily_operating_minutes) / 60.0
                    AS weekly_operating_hours
            FROM daily_operating_duration
            GROUP BY
                business_id,
                zcta
        )

        SELECT
            zcta,
            AVG(weekly_operating_hours) AS avg_weekly_hours
        FROM restaurant_weekly_hours
        GROUP BY zcta
    """

    return spark.sql(sql_query)


# Build average weekly operating hours dataset
df_average_weekly_hours = build_average_weekly_hours(spark)


# Register a temporary SQL view
df_average_weekly_hours.createOrReplaceTempView(
    "average_weekly_hours"
)

# Calculate average review rating for the years 2017-2019
def build_average_review_rating(spark):

    sql_query = """
        SELECT
            e.zcta,
            AVG(rv.stars) AS avg_review_rating
        FROM review rv
        INNER JOIN restaurants r
            ON rv.business_id = r.business_id
        INNER JOIN eligible_postal_codes e
            ON r.postal_code = e.zcta
        WHERE rv.year IN (2017, 2018, 2019)
        GROUP BY e.zcta
    """

    return spark.sql(sql_query)

# Build average review rating dataset
df_average_review_rating = build_average_review_rating(spark)


# Register a temporary SQL view
df_average_review_rating.createOrReplaceTempView(
    "average_review_rating"
)

# Combine all restaurant metrics per postal code
def build_combined_restaurant_metrics(spark):

    sql_query = """
        SELECT
            d.zcta,
            d.median_household_income,
            d.population,
            d.restaurant_count,
            d.restaurant_density,
            p.avg_price_range,
            h.avg_weekly_hours,
            r.avg_review_rating

        FROM restaurant_density d

        LEFT JOIN average_price_range p
            ON d.zcta = p.zcta

        LEFT JOIN average_weekly_hours h
            ON d.zcta = h.zcta

        LEFT JOIN average_review_rating r
            ON d.zcta = r.zcta
    """

    return spark.sql(sql_query)

# Build combined restaurant metrics dataset
df_combined_restaurant_metrics = (
    build_combined_restaurant_metrics(spark)
)


# Register a temporary SQL view
df_combined_restaurant_metrics.createOrReplaceTempView(
    "combined_restaurant_metrics"
)

# Rank postal codes by household income
def build_income_rankings(spark):

    sql_query = """
        SELECT
            *,

            ROW_NUMBER() OVER (
                ORDER BY median_household_income DESC, zcta ASC
            ) AS high_income_rank,

            ROW_NUMBER() OVER (
                ORDER BY median_household_income ASC, zcta ASC
            ) AS low_income_rank

        FROM combined_restaurant_metrics
    """

    return spark.sql(sql_query)

   # Build income rankings dataset
df_income_rankings = build_income_rankings(spark)


# Register a temporary SQL view
df_income_rankings.createOrReplaceTempView(
    "income_rankings"
)

# Calculate Pearson correlations for the three income groups
def build_income_correlations(spark):

    sql_query = """
        WITH income_groups AS (
            SELECT
                *,
                EXPLODE(
                    FILTER(
                        ARRAY(
                            'all_postal_codes',

                            CASE
                                WHEN high_income_rank <= 10
                                THEN 'top_10_income'
                            END,

                            CASE
                                WHEN low_income_rank <= 10
                                THEN 'bottom_10_income'
                            END
                        ),
                        x -> x IS NOT NULL
                    )
                ) AS income_group

            FROM income_rankings
        )

        SELECT
            income_group,

            COUNT(*) AS postal_code_count,

            CORR(
                median_household_income,
                restaurant_density
            ) AS corr_income_density,

            CORR(
                median_household_income,
                avg_price_range
            ) AS corr_income_price,

            CORR(
                median_household_income,
                avg_weekly_hours
            ) AS corr_income_hours,

            CORR(
                median_household_income,
                avg_review_rating
            ) AS corr_income_rating

        FROM income_groups

        GROUP BY income_group

        ORDER BY
            CASE income_group
                WHEN 'all_postal_codes' THEN 1
                WHEN 'top_10_income' THEN 2
                WHEN 'bottom_10_income' THEN 3
            END
    """

    return spark.sql(sql_query)

# Build the final income correlations dataset
df_income_correlations = build_income_correlations(spark)

# Execute and measure query execution time
t0 = time.perf_counter()

results = df_income_correlations.collect()

elapsed = time.perf_counter() - t0

# Display Pearson correlation results
print("\n===== INCOME CORRELATION RESULTS =====")

spark.createDataFrame(
    results,
    schema=df_income_correlations.schema
).show(truncate=False)

# Display restaurant metrics per postal code
print("\n===== RESTAURANT METRICS PER POSTAL CODE =====")

postal_code_results = df_income_rankings.orderBy("zcta").collect()

spark.createDataFrame(
    postal_code_results,
    schema=df_income_rankings.schema
).orderBy("zcta").show(
    n=len(postal_code_results),
    truncate=False
)

# Display ACS data quality statistics
print("\n===== ACS DATA QUALITY STATISTICS =====")

df_acs_statistics.show(truncate=False)


# Display unmatched business statistics
print("\n===== UNMATCHED BUSINESSES =====")

df_unmatched_business_statistics.show(truncate=False)

# Display the inferred schemas of VARIANT fields
print("\n===== VARIANT SCHEMAS =====")

spark.sql("""
    SELECT
        SCHEMA_OF_VARIANT_AGG(attributes) AS attributes_schema,
        SCHEMA_OF_VARIANT_AGG(hours) AS hours_schema
    FROM restaurants
""").show(truncate=False)

# Display the physical execution plan
print("\n===== PHYSICAL EXECUTION PLAN =====")

df_income_correlations.explain(mode="formatted")

# Display execution time
print(f"\nExecution time: {elapsed:.4f} seconds")


# Stop Spark Session
spark.stop()