"""Tests for K-means clustering, k selection and cluster profiles."""

import math
from datetime import date

import pytest

from bank_customer_segmentation.features.transform_dates import add_age, filter_valid_age
from bank_customer_segmentation.features.transform_numeric import add_log_features
from bank_customer_segmentation.models.clustering import (
    SEED,
    build_cluster_pipeline,
    build_cluster_profiles,
    fit_kmeans,
    run_kmeans,
    select_k,
    silhouette_score,
)

SCHEMA = (
    "CustomerID STRING, CustomerDOB STRING, CustGender STRING, CustLocation STRING, "
    "CustAccountBalance DOUBLE, TransactionAmount DOUBLE, tx_date DATE, is_dob_invalid INT"
)

ROWS = [
    ("C1", "1/1/1990", "M", "MUMBAI", 1000.0, 100.0, date(2016, 8, 10), 0),
    ("C2", "1/1/1990", "F", "MUMBAI", 900.0, 110.0, date(2016, 8, 10), 0),
    ("C3", "1/1/1985", "M", "DELHI", 50000.0, 5000.0, date(2016, 8, 10), 0),
    ("C4", "1/1/1985", "F", "DELHI", 51000.0, 5100.0, date(2016, 8, 10), 0),
    ("C5", "1/1/1800", "M", "OTHER", 20.0, 5.0, date(2016, 8, 10), 1),
]


def _raw(spark):
    return spark.createDataFrame(ROWS, schema=SCHEMA)


def _features(spark):
    return add_log_features(_raw(spark))


def _vectorized(spark):
    base = add_age(_features(spark))
    valid = filter_valid_age(base)
    pipeline = build_cluster_pipeline()
    return pipeline.fit(valid).transform(valid)


def test_cluster_pipeline_produces_features_of_expected_size(spark):
    rows = _vectorized(spark).select("features").collect()
    lengths = {len(r["features"].toArray().tolist()) for r in rows}

    # 3 numéricas + 2 género + 2 ubicación (handleInvalid=keep reserva __unknown)
    assert lengths == {7}
    assert all(
        all(math.isfinite(x) for x in r["features"].toArray().tolist())
        for r in rows
    )


def test_fit_kmeans_is_reproducible(spark):
    vectorized = _vectorized(spark)
    a = fit_kmeans(vectorized, 2, SEED).summary.trainingCost
    b = fit_kmeans(vectorized, 2, SEED).summary.trainingCost

    assert a == pytest.approx(b)


def test_silhouette_in_range(spark):
    vectorized = _vectorized(spark)
    preds = fit_kmeans(vectorized, 2, SEED).transform(vectorized)

    assert -1.0 <= silhouette_score(vectorized, preds) <= 1.0


def test_select_k_returns_metrics_for_range(spark):
    metrics = select_k(_vectorized(spark), k_range=(2, 3)).orderBy("k").collect()

    assert [r["k"] for r in metrics] == [2, 3]
    assert all(r["silhouette"] is not None for r in metrics)
    assert all(r["wssse"] >= 0 for r in metrics)


def test_build_cluster_profiles_shares_sum_to_100(spark):
    vectorized = _vectorized(spark)
    preds = fit_kmeans(vectorized, 2, SEED).transform(vectorized)
    profiles = build_cluster_profiles(preds).collect()

    assert abs(sum(r["share_pct"] for r in profiles) - 100.0) < 0.5
    assert all(r["cluster_id"] in {0, 1} for r in profiles)
    assert all(r["median_balance"] >= 0 for r in profiles)
    assert all(r["top_location"] is not None for r in profiles)
    assert all(r["top_gender"] is not None for r in profiles)


def test_run_kmeans_end_to_end(spark):
    result = run_kmeans(_raw(spark), k_range=(2,))

    assert result.best_k == 2
    assert 1 <= result.profiles.count() <= 2
    assert abs(sum(r["share_pct"] for r in result.profiles.collect()) - 100.0) < 0.5