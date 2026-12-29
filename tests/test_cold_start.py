"""Tests for the temporal cold-start split and first-interaction window."""

from datetime import date

from pyspark.sql import functions as F

from bank_customer_segmentation.features.cold_start import (
    CUTOFF_DATE,
    build_cold_start_windows,
    first_interaction,
    split_by_cutoff,
)

SCHEMA = (
    "TransactionID STRING, CustomerID STRING, tx_date DATE, "
    "TransactionTime INT, TransactionAmount DOUBLE, CustAccountBalance DOUBLE"
)

TRANSACTIONS = [
    ("T1", "C1", date(2016, 8, 10), 100000, 100.0, 5000.0),
    ("T2", "C1", date(2016, 8, 10), 120000, 50.0, 5000.0),
    ("T3", "C1", date(2016, 9, 5), 90000, 999.0, 4000.0),
    ("T4", "C2", date(2016, 9, 2), 110000, 10.0, 2000.0),
    ("T5", "C3", date(2016, 8, 31), 235959, 20.0, 1000.0),
    ("T6", "C4", date(2016, 8, 15), 80000, 30.0, 3000.0),
    ("T7", "C4", date(2016, 8, 14), 80000, 40.0, 3000.0),
    ("T8", "C5", date(2016, 9, 1), 0, 50.0, 2500.0),
    ("T9", "C6", date(2016, 8, 20), 80000, 60.0, 6000.0),
    ("T10", "C6", date(2016, 8, 20), 80000, 70.0, 6000.0),
]


def _transactions(spark):
    return spark.createDataFrame(TRANSACTIONS, schema=SCHEMA)


def test_split_by_cutoff_respects_boundaries(spark):
    df = _transactions(spark)
    window, holdout = split_by_cutoff(df)

    assert {r["TransactionID"] for r in window.collect()} == {
        "T1", "T2", "T5", "T6", "T7", "T9", "T10"
    }
    assert {r["TransactionID"] for r in holdout.collect()} == {"T3", "T4", "T8"}
    assert window.count() + holdout.count() == df.count()


def test_first_interaction_ranks_within_customer(spark):
    window, _ = split_by_cutoff(_transactions(spark))
    ranks = {
        r["TransactionID"]: r["tx_rank"]
        for r in first_interaction(window).collect()
    }

    assert ranks["T1"] == 1
    assert ranks["T2"] == 2
    assert ranks["T7"] == 1
    assert ranks["T6"] == 2
    assert ranks["T10"] == 1  # same date/time as T9; TransactionID breaks the tie
    assert ranks["T9"] == 2


def test_first_interaction_orders_null_time_last(spark):
    df = spark.createDataFrame(
        [
            ("T11", "C7", date(2016, 8, 20), None, 10.0, 1000.0),
            ("T12", "C7", date(2016, 8, 20), 90000, 20.0, 1000.0),
        ],
        schema=SCHEMA,
    )
    ranks = {r["TransactionID"]: r["tx_rank"] for r in first_interaction(df).collect()}

    assert ranks == {"T12": 1, "T11": 2}


def test_features_keep_one_earliest_row_per_customer(spark):
    features, _ = build_cold_start_windows(_transactions(spark))

    by_customer = {r["CustomerID"]: r["TransactionID"] for r in features.collect()}
    assert by_customer == {"C1": "T1", "C3": "T5", "C4": "T7", "C6": "T10"}
    assert features.count() == len(by_customer)


def test_features_exclude_post_cutoff_rows_and_customers(spark):
    features, holdout = build_cold_start_windows(_transactions(spark))

    feature_ids = {r["TransactionID"] for r in features.collect()}
    assert feature_ids.isdisjoint({"T3", "T4", "T8"})
    assert {r["CustomerID"] for r in features.collect()} == {"C1", "C3", "C4", "C6"}
    assert "C2" not in {r["CustomerID"] for r in features.collect()}
    assert {r["CustomerID"] for r in holdout.collect()} == {"C1", "C2", "C5"}


def test_features_ignore_future_rows_entirely(spark):
    """Anti-leak guarantee: removing post-cutoff rows leaves features identical."""
    full = _transactions(spark)
    truncated = full.filter(F.col("tx_date") < F.to_date(F.lit(CUTOFF_DATE)))

    features_full, _ = build_cold_start_windows(full)
    features_truncated, _ = build_cold_start_windows(truncated)

    def as_dict(df):
        return {
            r["TransactionID"]: (
                r["CustomerID"],
                str(r["tx_date"]),
                r["TransactionTime"],
                r["TransactionAmount"],
            )
            for r in df.collect()
        }

    assert CUTOFF_DATE == "2016-09-01"
    assert as_dict(features_full) == as_dict(features_truncated)