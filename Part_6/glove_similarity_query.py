import sys
import time
from pyspark.sql import SparkSession

# Select execution mode
MODE = sys.argv[1] if len(sys.argv) > 1 else "nearest"

if MODE not in ("nearest", "nearest_comparison", "order_by"):
    raise ValueError("Invalid execution mode")

# Initialize Spark Session
spark = (
    SparkSession.builder
    .appName("Benchmark_GloVe_Similarity")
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
print("Execution mode:", MODE)

# Paths to the Parquet datasets
PARQUET_GLOVE_PATH = 'hdfs:///advdb/parquet/glove_100d'
PARQUET_YELP_BUSINESS_PATH = 'hdfs:///advdb/parquet/yelp_business'

# Read the Parquet datasets
df_glove = spark.read.parquet(PARQUET_GLOVE_PATH)
df_business = spark.read.parquet(PARQUET_YELP_BUSINESS_PATH)

# Register temporary SQL views
df_glove.createOrReplaceTempView("glove")
df_business.createOrReplaceTempView("business")

# Select target words and their GloVe vectors
def build_target_words(spark):

    sql_query = """
        SELECT
            word,
            vec
        FROM glove
        WHERE word IN (
            'pizza',
            'sushi',
            'coffee',
            'vegan',
            'museum'
        )
    """

    return spark.sql(sql_query)

# Build target words dataset
df_target_words = build_target_words(spark)

# Register a temporary SQL view
df_target_words.createOrReplaceTempView(
    "target_words"
)

# Number of nearest neighbors
TOP_WORDS = 10
TOP_CATEGORIES = 5

# Target word for the alternative implementation
COMPARISON_WORD = "pizza"

# Find the nearest GloVe words using cosine similarity
def build_nearest_words(spark):

    sql_query = f"""
        WITH nearest_candidates AS (
            SELECT
                q.word AS word,
                t.word AS neighbor,
                VECTOR_COSINE_SIMILARITY(
                    q.vec,
                    t.vec
                ) AS similarity

            FROM target_words q

            JOIN glove t
            EXACT NEAREST {TOP_WORDS + 1}
            BY SIMILARITY
                VECTOR_COSINE_SIMILARITY(q.vec, t.vec)
        ),

        ranked_neighbors AS (
            SELECT
                word,
                neighbor,
                similarity,

                ROW_NUMBER() OVER (
                    PARTITION BY word
                    ORDER BY similarity DESC, neighbor ASC
                ) AS rank

            FROM nearest_candidates
            WHERE word <> neighbor
        )

        SELECT
            word,
            rank,
            neighbor,
            similarity

        FROM ranked_neighbors

        WHERE rank <= {TOP_WORDS}

        ORDER BY word, rank
    """

    return spark.sql(sql_query)

# Build the nearest words dataset
df_nearest_words = build_nearest_words(spark)

# Find nearest words using ORDER BY and LIMIT
def build_order_by_words(spark):

    sql_query = f"""
        WITH similarities AS (
            SELECT
                q.word AS word,
                t.word AS neighbor,

                VECTOR_COSINE_SIMILARITY(
                    q.vec,
                    t.vec
                ) AS similarity

            FROM target_words q
            CROSS JOIN glove t

            WHERE q.word = '{COMPARISON_WORD}'
                AND q.word <> t.word
        ),

        top_neighbors AS (
            SELECT
                word,
                neighbor,
                similarity

            FROM similarities

            ORDER BY similarity DESC, neighbor ASC

            LIMIT {TOP_WORDS}
        )

        SELECT
            word,

            ROW_NUMBER() OVER (
                ORDER BY similarity DESC, neighbor ASC
            ) AS rank,

            neighbor,
            similarity

        FROM top_neighbors

        ORDER BY rank
    """

    return spark.sql(sql_query)

# Build the alternative nearest words dataset
df_order_by_words = build_order_by_words(spark)

# Find nearest words for the comparison word using NEAREST BY
def build_nearest_comparison(spark):

    sql_query = f"""
        WITH comparison_target AS (
            SELECT word, vec
            FROM target_words
            WHERE word = '{COMPARISON_WORD}'
        ),

        nearest_candidates AS (
            SELECT
                q.word AS word,
                t.word AS neighbor,

                VECTOR_COSINE_SIMILARITY(
                    q.vec,
                    t.vec
                ) AS similarity

            FROM comparison_target q

            JOIN glove t
            EXACT NEAREST {TOP_WORDS + 1}
            BY SIMILARITY
                VECTOR_COSINE_SIMILARITY(q.vec, t.vec)
        ),

        ranked_neighbors AS (
            SELECT
                word,
                neighbor,
                similarity,

                ROW_NUMBER() OVER (
                    ORDER BY similarity DESC, neighbor ASC
                ) AS rank

            FROM nearest_candidates
            WHERE word <> neighbor
        )

        SELECT
            word,
            rank,
            neighbor,
            similarity

        FROM ranked_neighbors

        WHERE rank <= {TOP_WORDS}

        ORDER BY rank
    """

    return spark.sql(sql_query)

# Build the NEAREST BY comparison dataset
df_nearest_comparison = build_nearest_comparison(spark)

# Extract individual Yelp business categories
def build_business_categories(spark):

    sql_query = """
        WITH exploded_categories AS (
            SELECT
                business_id,
                EXPLODE(SPLIT(categories, ',')) AS category

            FROM business

            WHERE categories IS NOT NULL
        )

        SELECT DISTINCT
            business_id,
            TRIM(category) AS category

        FROM exploded_categories

        WHERE TRIM(category) <> ''
    """

    return spark.sql(sql_query)

# Build the business categories dataset
df_business_categories = build_business_categories(spark)

# Register a temporary SQL view
df_business_categories.createOrReplaceTempView(
    "business_categories"
)

# Count the number of businesses per category
def build_category_counts(spark):

    sql_query = """
        SELECT
            category,
            COUNT(DISTINCT business_id) AS business_count

        FROM business_categories

        GROUP BY category
    """

    return spark.sql(sql_query)

# Build the category counts dataset
df_category_counts = build_category_counts(spark)

# Register a temporary SQL view
df_category_counts.createOrReplaceTempView(
    "category_counts"
)

# Tokenize Yelp category names
def build_category_tokens(spark):

    sql_query = """
        WITH tokenized_categories AS (
            SELECT
                category,

                EXPLODE(
                    SPLIT(LOWER(category), '[^a-z]+')
                ) AS token

            FROM category_counts
        )

        SELECT
            category,
            token

        FROM tokenized_categories

        WHERE token <> ''
    """

    return spark.sql(sql_query)

# Build the category tokens dataset
df_category_tokens = build_category_tokens(spark)

# Register a temporary SQL view
df_category_tokens.createOrReplaceTempView(
    "category_tokens"
)

# Match category tokens with GloVe vectors
def build_category_word_vectors(spark):

    sql_query = """
        SELECT
            c.category,
            c.token,
            g.vec

        FROM category_tokens c

        INNER JOIN glove g
            ON c.token = g.word
    """

    return spark.sql(sql_query)

# Build the category word vectors dataset
df_category_word_vectors = build_category_word_vectors(spark)

# Register a temporary SQL view
df_category_word_vectors.createOrReplaceTempView(
    "category_word_vectors"
)

# Compute the average GloVe vector for each category
def build_category_vectors(spark):

    sql_query = """
        SELECT
            category,
            VECTOR_AVG(vec) AS vec

        FROM category_word_vectors

        GROUP BY category
    """

    return spark.sql(sql_query)

# Build the category vectors dataset
df_category_vectors = build_category_vectors(spark)

# Register a temporary SQL view
df_category_vectors.createOrReplaceTempView(
    "category_vectors"
)

# Count categories without a GloVe vector
def build_missing_category_vectors(spark):

    sql_query = """
        SELECT
            COUNT(*) AS categories_without_vector

        FROM category_counts c

        LEFT ANTI JOIN category_vectors v
            ON c.category = v.category
    """

    return spark.sql(sql_query)

# Build the missing category vectors dataset
df_missing_category_vectors = (
    build_missing_category_vectors(spark)
)

# Find the nearest Yelp categories using cosine similarity
def build_nearest_categories(spark):

    sql_query = f"""
        WITH nearest_categories AS (
            SELECT
                q.word AS word,
                v.category AS category,

                VECTOR_COSINE_SIMILARITY(
                    q.vec,
                    v.vec
                ) AS similarity

            FROM target_words q

            JOIN category_vectors v
            EXACT NEAREST {TOP_CATEGORIES}
            BY SIMILARITY
                VECTOR_COSINE_SIMILARITY(q.vec, v.vec)
        ),

        ranked_categories AS (
            SELECT
                word,
                category,
                similarity,

                ROW_NUMBER() OVER (
                    PARTITION BY word
                    ORDER BY similarity DESC, category ASC
                ) AS rank

            FROM nearest_categories
        )

        SELECT
            r.word,
            r.rank,
            r.category,
            r.similarity,
            c.business_count

        FROM ranked_categories r

        INNER JOIN category_counts c
            ON r.category = c.category

        ORDER BY r.word, r.rank
    """

    return spark.sql(sql_query)

# Build the nearest categories dataset
df_nearest_categories = build_nearest_categories(spark)

# Select queries according to the execution mode
if MODE == "nearest":

    queries = [
        ("Query 6a - Nearest words", df_nearest_words),
        ("Query 6b - Nearest categories", df_nearest_categories)
    ]

elif MODE == "nearest_comparison":

    queries = [
        ("NEAREST BY comparison", df_nearest_comparison)
    ]

else:

    queries = [
        ("ORDER BY LIMIT comparison", df_order_by_words)
    ]

# Execute and benchmark the selected queries
total_elapsed = 0.0

for query_name, df_query in queries:

    print("\n" + "=" * 70)
    print(query_name)
    print("=" * 70)

    # Display the initial physical plan
    print("\nInitial physical plan:")
    df_query.explain(mode="formatted")

    # Measure query execution time
    t0 = time.perf_counter()

    results = df_query.collect()

    elapsed = time.perf_counter() - t0
    total_elapsed += elapsed

    # Display all collected results
    print("\nQuery results:")

    spark.createDataFrame(
        results,
        schema=df_query.schema
    ).orderBy("word", "rank").show(
        n=len(results),
        truncate=False
    )

    # Display the physical plan after execution
    print("\nPhysical plan after execution:")
    df_query.explain(mode="formatted")

    print("\nNumber of results:", len(results))
    print(f"Execution time: {elapsed:.3f} seconds")

# Display categories without a GloVe vector
if MODE == "nearest":

    print("\n" + "=" * 70)
    print("Categories without a GloVe vector")
    print("=" * 70)

    missing_results = df_missing_category_vectors.collect()

    print(
        "Categories without vector:",
        missing_results[0]["categories_without_vector"]
    )

# Display total execution time
print("\n" + "=" * 70)
print(f"Total execution time: {total_elapsed:.3f} seconds")
print("=" * 70)

# Stop Spark Session
spark.stop()