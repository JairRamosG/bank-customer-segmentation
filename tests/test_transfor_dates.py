"""Tests for the date transforms: computed age and valid-age filtering."""

from datetime import date

from bank_customer_segmentation.features.transform_dates import add_age, filter_valid_age

SCHEMA = "CustomerDOB STRING, tx_date DATE, is_dob_invalid INT"


def test_add_age_computes_age_and_nulls_invalid(spark):
    df = spark.createDataFrame(
        [
            ("1/1/1990", date(2016, 8, 10), 0),
            ("1/1/1985", date(2016, 8, 10), 0),
            ("1/1/1800", date(2016, 8, 10), 1),
            ("nan", date(2016, 8, 10), 1),
        ],
        schema=SCHEMA,
    )
    ages = {r["CustomerDOB"]: r["age"] for r in add_age(df).collect()}

    assert ages["1/1/1990"] == 26
    assert ages["1/1/1985"] == 31
    assert ages["1/1/1800"] is None
    assert ages["nan"] is None


def test_add_age_falls_back_to_current_date(spark):
    df = spark.createDataFrame(
        [("1/1/1990", 0)], schema="CustomerDOB STRING, is_dob_invalid INT"
    )
    ages = add_age(df)

    assert all(r["age"] is not None and r["age"] >= 0 for r in ages.collect())


def test_filter_valid_age_uses_default_min_18(spark):
    df = spark.createDataFrame(
        [
            ("A", "1/1/1999", date(2016, 8, 10), 0),  # 17 años
            ("B", "1/1/1998", date(2016, 8, 10), 0),  # 18 años
            ("C", "1/1/1990", date(2016, 8, 10), 0),  # 26 años
            ("D", "1/1/1866", date(2016, 8, 10), 0),  # 150 años
        ],
        schema="CustomerID STRING, CustomerDOB STRING, tx_date DATE, is_dob_invalid INT",
    )
    kept = {
        r["CustomerID"]
        for r in filter_valid_age(add_age(df)).select("CustomerID").collect()
    }

    assert kept == {"B", "C"}