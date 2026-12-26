"""
Limpieza de los hallazgos encontrados en el EDA
"""

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, trim, upper, when

def flag_invalid_dob(df: DataFrame) -> DataFrame:
    "Marca las fechas corruptas con 1"
    dob = trim(col("CustomerDOB"))
    invalid = dob.isNull() | (upper(dob) == "NAN") | (dob == "1/1/1800")
    return df.withColumn("is_dob_invalid", when(invalid, 1).otherwise(0))

def normalize_gender(df: DataFrame) -> DataFrame:
    "Normaliza el género a M / F / OTHER"
    gender = upper(trim(col("CustGender")))
    return df.withColumn(
        "CustGender",
        when(gender.isNull(), "OTHER")
        .when(gender == "M", "M")
        .when(gender == "F", "F")
        .otherwise("OTHER")
    )

def clean_location(df: DataFrame, top_n: int = 10) -> DataFrame:
    """Normaliza top ubicaciones y el resto es OTHER"""
    cleaned = df.withColumn("CustLocation", upper(trim(col("CustLocation"))))

    top_locations = (
        cleaned.groupBy("CustLocation")
        .count()
        .orderBy(col("count").desc(), col("CustLocation").asc())
        .limit(top_n)
    )
    top_list = [r["CustLocation"] for r in top_locations.collect()]

    return cleaned.withColumn(
        "CustLocation",
        when(col("CustLocation").isin(top_list), col("CustLocation")).otherwise("OTHER"),
    )

def clean(df: DataFrame, top_locations: int = 30) -> DataFrame:
    "Aplica la limpieza de los hallazgos en el EDA"
    df = flag_invalid_dob(df)
    df = normalize_gender(df)
    df = clean_location(df, top_n = top_locations)
    return df