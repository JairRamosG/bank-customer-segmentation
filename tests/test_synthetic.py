"""Tests for deterministic synthetic acquisition proxies."""

from datetime import date

import pytest
from pyspark.sql import functions as F

from bank_customer_segmentation.features.cold_start import (
    CUTOFF_DATE,
    build_cold_start_windows,
)
from bank_customer_segmentation.features.synthetic import (
    ACQUISITION_CHANNELS,
    CAMPAIGN_RATE_PERCENT,
    CHANNEL_THRESHOLDS,
    SEED,
    SYNTHETIC_COLUMNS,
    add_synthetic_acquisition,
)

SCHEMA = (
    "TransactionID STRING, CustomerID STRING, tx_date DATE, "
    "TransactionTime INT, TransactionAmount DOUBLE, CustAccountBalance DOUBLE"
)

TRANSACTIONS = [
    ("T1", "C1", date(2016, 8, 10), 100000, 100.0, 5000.0),
    ("T2", "C1", date(2016, 8, 10), 120000, 50.0, 5000.0),
    ("T3", "C2", date(2016, 8, 12), 80000, 120.0, 3000.0),
    ("T4", "C3", date(2016, 9, 5), 90000, 999.0, 4000.0),
    ("T5", "C4", date(2016, 8, 20), 70000, 60.0, 2500.0),
]


def _transactions(spark):
    return spark.createDataFrame(TRANSACTIONS, schema=SCHEMA)


def _customer_map(df):
    return {
        r["CustomerID"]: (
            r["synthetic_acq_channel"],
            r["synthetic_campaign_flag"],
        )
        for r in df.collect()
    }


def test_contract_constants():
    assert SEED == 42
    assert len(SYNTHETIC_COLUMNS) == 2
    assert all(col.startswith("synthetic_") for col in SYNTHETIC_COLUMNS)
    assert CHANNEL_THRESHOLDS[-1][0] == 100
    assert tuple(label for _, label in CHANNEL_THRESHOLDS) == ACQUISITION_CHANNELS
    assert 0 < CAMPAIGN_RATE_PERCENT < 100


def test_adds_marked_synthetic_columns_without_nulls(spark):
    result = add_synthetic_acquisition(_transactions(spark))
    rows = result.collect()

    assert len(rows) == len(TRANSACTIONS)
    assert set(SYNTHETIC_COLUMNS) <= set(result.columns)
    for row in rows:
        assert row["synthetic_acq_channel"] in ACQUISITION_CHANNELS
        assert row["synthetic_campaign_flag"] in (0, 1)


def test_rejects_null_customer_id(spark):
    df = spark.createDataFrame(
        [(None, 10.0)], schema="CustomerID STRING, TransactionAmount DOUBLE"
    )

    with pytest.raises(ValueError, match="CustomerID"):
        add_synthetic_acquisition(df)


def test_same_customer_keeps_same_values_across_rows_and_runs(spark):
    df = _transactions(spark)
    first = add_synthetic_acquisition(df)
    second = add_synthetic_acquisition(df)

    assert _customer_map(first) == _customer_map(second)
    by_customer = {}
    for row in first.collect():
        key = (row["synthetic_acq_channel"], row["synthetic_campaign_flag"])
        by_customer.setdefault(row["CustomerID"], set()).add(key)
    assert all(len(values) == 1 for values in by_customer.values())


def test_values_survive_row_order_and_repartition(spark):
    df = _transactions(spark)
    base = add_synthetic_acquisition(df)
    shuffled = add_synthetic_acquisition(
        df.orderBy(F.desc("TransactionID")).repartition(3)
    )

    assert _customer_map(base) == _customer_map(shuffled)


def test_synthetic_columns_ignore_future_window(spark):
    full = _transactions(spark)
    truncated = full.filter(F.col("tx_date") < F.to_date(F.lit(CUTOFF_DATE)))

    features_full, _ = build_cold_start_windows(full)
    features_truncated, _ = build_cold_start_windows(truncated)

    assert _customer_map(add_synthetic_acquisition(features_full)) == _customer_map(
        add_synthetic_acquisition(features_truncated)
    )


def test_synthetic_columns_ignore_transaction_metrics(spark):
    features, _ = build_cold_start_windows(_transactions(spark))
    original = add_synthetic_acquisition(features)
    mutated = add_synthetic_acquisition(
        features.withColumn("TransactionAmount", F.lit(9_999_999.0))
        .withColumn("CustAccountBalance", F.lit(0.0))
    )

    assert _customer_map(original) == _customer_map(mutated)


def test_channel_distribution_tracks_thresholds(spark):
    customers = spark.range(0, 5000).select(
        F.concat(F.lit("C"), F.col("id").cast("string")).alias("CustomerID")
    )
    enriched = add_synthetic_acquisition(customers)

    rows = enriched.groupBy("synthetic_acq_channel").count().collect()
    counts = {r["synthetic_acq_channel"]: r["count"] for r in rows}
    expected_weights = {
        label: (upper - lower) / 100
        for lower, (upper, label) in zip(
            (0,) + tuple(bound for bound, _ in CHANNEL_THRESHOLDS[:-1]),
            CHANNEL_THRESHOLDS,
        )
    }
    for label, expected in expected_weights.items():
        observed = counts[label] / 5000
        assert abs(observed - expected) < 0.04

    campaign_share = enriched.agg(F.avg("synthetic_campaign_flag")).collect()[0][0]
    assert abs(campaign_share - CAMPAIGN_RATE_PERCENT / 100) < 0.04