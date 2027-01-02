"""
Transormaciónes para variables de fechas
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

def add_age(
    df: DataFrame,
    dob_col: str = "CustomerDOB",
    reference_col: str = "tx_date"
) -> DataFrame:
    """
    Agrega columna de edad en años, a partir de fecha de nacimiento y fecha de referencia
    """
    if reference_col not in df.columns:
        reference_col = F.current_date()
    else:
        reference_col = F.col(reference_col)

    dob = F.to_date(F.trim(F.col(dob_col)), "d/M/yyyy")
    age = F.floor(F.months_between(reference_col, dob) / 12).cast("int")

    return df.withColumn(
        "age", 
        F.when(F.col("is_dob_invalid") == 1, F.lit(None)).otherwise(age)
    )

def filter_valid_age(
    df: DataFrame,
    min_age: int = 18,
    max_age: int = 120
) -> DataFrame:
    """
    Filtra filas con edades invalidas, menores a min_age o mayores a max_age
    """
    return df.filter(
        (F.col("age").isNotNull()) &
        (F.col("age").between(min_age, max_age))
    )