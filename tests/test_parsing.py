"""Tests for date parsing, time validation, and Parquet round-trip."""

from bank_customer_segmentation.data.parsing import (
    parse_transaction_date,
    validate_transaction_time,
    write_partitioned_parquet,
)


def test_parse_transaction_date(spark):
    df = spark.createDataFrame(
        [("2/8/16",), ("1/9/16",)], schema=["TransactionDate"]
    )
    result = parse_transaction_date(df)
    by_raw = {r["TransactionDate"]: r for r in result.collect()}

    # "2/8/16" → 2016-08-02 (agosto)
    assert str(by_raw["2/8/16"]["tx_date"]) == "2016-08-02"
    assert by_raw["2/8/16"]["tx_year"] == 2016
    assert by_raw["2/8/16"]["tx_month"] == 8

    # "1/9/16" → 2016-09-01 (septiembre)
    assert str(by_raw["1/9/16"]["tx_date"]) == "2016-09-01"
    assert by_raw["1/9/16"]["tx_month"] == 9


def test_validate_transaction_time(spark):
    df = spark.createDataFrame(
        [(143207,), (235959,), (999999,)], schema=["TransactionTime"]
    )
    result = validate_transaction_time(df)
    valid = {r["TransactionTime"]: r["tx_time_valid"] for r in result.collect()}

    assert valid[143207] is True
    assert valid[235959] is True
    assert valid[999999] is False


def test_parquet_roundtrip(spark, tmp_path):
    df = spark.createDataFrame([("2/8/16",)], schema=["TransactionDate"])
    parsed = parse_transaction_date(df)

    out = str(tmp_path / "tx")
    write_partitioned_parquet(parsed, out)

    read_back = spark.read.parquet(out)
    assert read_back.count() == 1
    assert "tx_year" in read_back.columns
    assert read_back.select("tx_year").first()[0] == 2016