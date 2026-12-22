"""Smoke test: inicia Spark y hace una transformación trivial."""


def test_spark_session_creates_and_counts(spark):
    df = spark.createDataFrame(
        [("a", 1), ("b", 2), ("a", 3)],
        schema=["key", "n"],
    )
    assert df.count() == 3


def test_spark_aggregates_correctly(spark):
    df = spark.createDataFrame(
        [("a", 1), ("b", 2), ("a", 3)],
        schema=["key", "n"],
    )
    result = df.groupBy("key").sum("n").collect()
    assert sorted((row["key"], row["sum(n)"]) for row in result) == [("a", 4), ("b", 2)]