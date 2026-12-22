"""Tests for raw CSV ingestion and TransactionID uniqueness validation."""

from pathlib import Path

from pyspark.sql.types import DoubleType, IntegerType, StringType

from bank_customer_segmentation.data.ingest import (
    find_duplicates,
    read_transactions,
)

FIXTURE = Path(__file__).parent / "fixtures" / "transactions_sample.csv"


def test_read_transactions_applies_explicit_schema(spark):
    df = read_transactions(str(FIXTURE), spark=spark)

    assert [f.name for f in df.schema.fields] == [
        "TransactionID",
        "CustomerID",
        "CustomerDOB",
        "CustGender",
        "CustLocation",
        "CustAccountBalance",
        "TransactionDate",
        "TransactionTime",
        "TransactionAmount",
    ]
    assert df.schema["TransactionID"].dataType == StringType()
    assert df.schema["CustAccountBalance"].dataType == DoubleType()
    assert df.schema["TransactionTime"].dataType == IntegerType()
    assert df.count() == 6


def test_find_duplicates(spark):
    df = read_transactions(str(FIXTURE), spark=spark)
    duplicates = find_duplicates(df)

    rows = {r["TransactionID"]: r["occurrences"] for r in duplicates.collect()}
    assert rows == {"T1": 2}