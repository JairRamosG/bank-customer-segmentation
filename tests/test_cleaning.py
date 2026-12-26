"""Tests for data cleaning: DOB flag, gender normalization, location grouping."""

from bank_customer_segmentation.data.cleaning import (
    clean_location,
    flag_invalid_dob,
    normalize_gender,
)

def test_flag_invalid_dob(spark):
    df = spark.createDataFrame(
        [
            ("A", "1/1/1800"),
            ("B", "nan"),
            ("C", None),
            ("D", "1/1/1990"),
            ("E", "NaN"),
        ],
        schema=["id", "CustomerDOB"],
    )
    result = flag_invalid_dob(df)
    flags = [r["is_dob_invalid"] for r in result.orderBy("id").collect()]
    assert flags == [1, 1, 1, 0, 1]

def test_normalize_gender(spark):
    df = spark.createDataFrame(
        [("M",), ("m",), ("F",), ("T",), (None,), ("",)],
        schema=["CustGender"],
    )
    result = normalize_gender(df)
    values = sorted(r["CustGender"] for r in result.collect())
    assert values == ["F", "M", "M", "OTHER", "OTHER", "OTHER"]

def test_clean_location_groups_long_tail(spark):
    df = spark.createDataFrame(
        [
            ("MUMBAI",),
            ("MUMBAI",),
            ("NEW DELHI",),
            ("NEW DELHI",),
            ("KOLKATA",),
            ("  chennai  ",),
            (None,),
        ],
        schema=["CustLocation"],
    )
    result = clean_location(df, top_n=2)
    locations = [r["CustLocation"] for r in result.collect()]

    assert locations.count("MUMBAI") == 2
    assert locations.count("NEW DELHI") == 2
    assert locations.count("OTHER") == 3