"""Tests for log1p transforms."""

import math

import pytest

from bank_customer_segmentation.features.transform_numeric import (
    add_log_features,
    filter_valid_features,
)

SCHEMA = (
    "CustomerID STRING, CustAccountBalance DOUBLE, TransactionAmount DOUBLE"
)


def test_add_log_features_matches_log1p(spark):
    df = spark.createDataFrame(
        [("C1", 0.0, 10.0), ("C2", 100.0, 0.0)],
        schema=SCHEMA,
    )
    rows = {r["CustomerID"]: r for r in add_log_features(df).collect()}

    assert rows["C1"]["log_balance"] == pytest.approx(0.0)
    assert rows["C1"]["log_amount"] == pytest.approx(math.log1p(10.0))
    assert rows["C2"]["log_balance"] == pytest.approx(math.log1p(100.0))
    assert rows["C2"]["log_amount"] == pytest.approx(0.0)


def test_add_log_features_nulls_invalid_domain(spark):
    df = spark.createDataFrame(
        [
            ("negative", -5.0, -0.5),
            ("null_balance", None, 1.0),
            ("nan_balance", float("nan"), 1.0),
        ],
        schema=SCHEMA,
    )
    result = add_log_features(df)
    rows = {r["CustomerID"]: r for r in result.collect()}

    assert rows["negative"]["log_balance"] is None
    assert rows["negative"]["log_amount"] is None
    assert rows["null_balance"]["log_balance"] is None
    assert rows["null_balance"]["log_amount"] == pytest.approx(math.log1p(1.0))
    assert rows["nan_balance"]["log_balance"] is None

    for row in result.select("log_balance", "log_amount").collect():
        for value in row:
            assert value is None or math.isfinite(value)


def test_filter_valid_features_drops_null_and_nan(spark):
    df = spark.createDataFrame(
        [
            ("ok", 1.0, 2.0),
            ("null_balance", None, 2.0),
            ("nan_amount", 1.0, float("nan")),
        ],
        schema=SCHEMA,
    )
    result = filter_valid_features(add_log_features(df))

    assert [r["CustomerID"] for r in result.collect()] == ["ok"]
