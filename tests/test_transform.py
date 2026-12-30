"""Tests for log1p transforms and the MLlib scaling pipeline."""

import math

import pytest

from bank_customer_segmentation.features.transforms import (
    FEATURE_COLS,
    SCALED_VECTOR_COL,
    add_log_features,
    build_feature_pipeline,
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


def test_pipeline_outputs_finite_unit_variance_features(spark):
    df = spark.createDataFrame(
        [
            ("C1", 10.0, 1.0),
            ("C2", 20.0, 2.0),
            ("C3", 30.0, 3.0),
            ("C4", 40.0, 4.0),
        ],
        schema=SCHEMA,
    )
    features = filter_valid_features(add_log_features(df))
    model = build_feature_pipeline().fit(features)
    rows = model.transform(features).select(SCALED_VECTOR_COL).collect()
    vectors = [r[SCALED_VECTOR_COL].toArray().tolist() for r in rows]

    assert all(len(vec) == len(FEATURE_COLS) for vec in vectors)
    assert all(math.isfinite(x) for vec in vectors for x in vec)

    for index in range(len(FEATURE_COLS)):
        values = [vec[index] for vec in vectors]
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        assert mean == pytest.approx(0.0, abs=1e-6)
        assert math.sqrt(variance) == pytest.approx(1.0, abs=1e-6)


def test_scaler_is_fitted_on_cold_start_features_only(spark):
    train = filter_valid_features(
        add_log_features(
            spark.createDataFrame(
                [("T1", 10.0, 1.0), ("T2", 20.0, 2.0)], schema=SCHEMA
            )
        )
    )
    holdout = filter_valid_features(
        add_log_features(
            spark.createDataFrame(
                [("H1", 1_000_000.0, 500_000.0)], schema=SCHEMA
            )
        )
    )

    model = build_feature_pipeline().fit(train)
    scaler = model.stages[1]
    expected_balance = (math.log1p(10.0) + math.log1p(20.0)) / 2
    expected_amount = (math.log1p(1.0) + math.log1p(2.0)) / 2

    assert scaler.mean.toArray().tolist() == pytest.approx(
        [expected_balance, expected_amount]
    )

    out = model.transform(holdout).collect()
    assert len(out) == 1
    assert all(
        math.isfinite(x) for x in out[0][SCALED_VECTOR_COL].toArray().tolist()
    )


def test_pipeline_fit_is_reproducible(spark):
    df = filter_valid_features(
        add_log_features(
            spark.createDataFrame(
                [
                    ("C1", 10.0, 1.0),
                    ("C2", 20.0, 2.0),
                    ("C3", 30.0, 3.0),
                ],
                schema=SCHEMA,
            )
        )
    )

    means, stds, outputs = [], [], []
    for _ in range(2):
        model = build_feature_pipeline().fit(df)
        scaler = model.stages[1]
        means.append(scaler.mean.toArray().tolist())
        stds.append(scaler.std.toArray().tolist())
        rows = model.transform(df).orderBy("CustomerID").collect()
        outputs.append(
            [r[SCALED_VECTOR_COL].toArray().tolist() for r in rows]
        )

    assert means[0] == pytest.approx(means[1])
    assert stds[0] == pytest.approx(stds[1])
    flat_a = [x for vec in outputs[0] for x in vec]
    flat_b = [x for vec in outputs[1] for x in vec]
    assert flat_a == pytest.approx(flat_b)