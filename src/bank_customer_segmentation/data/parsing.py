"""
Parseo de TransactionDate (str) y validación de TransactionTime (int)
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

PROCESSED_PATH = "data/processed/transaction"

def parse_transaction_date(df: DataFrame) -> DataFrame:
    """
    Parsear la fecha (d/M/yy) y extraer los componentes calendario
    """
    tx_date = F.to_date(F.trim(F.col("TransactionDate")), "d/M/yy")
    return(
        df.withColumn("tx_date", tx_date)
        .withColumn("tx_year", F.year("tx_date"))
        .withColumn("tx_month", F.month("tx_date"))
        .withColumn("tx_dow", F.dayofweek("tx_date"))
    )

def validate_transaction_time(df: DataFrame) -> DataFrame:
    """
    Valida el rango de valores de la fechas de HHMMSS a 235959
    """
    in_range = (F.col("TransactionTime") >= 0) & (F.col("TransactionTime") <= 235959)
    return(df.withColumn("tx_time_valid", in_range))

def write_partitioned_parquet(df: DataFrame, path: str) -> DataFrame:
    """
    Escribir el dataset particionado en mes y año pero en parquet
    """
    df.write.partitionBy("tx_year", "tx_month").mode("overwrite").parquet(path)

def parse_transactions(df: DataFrame, parquet_path: str | None = PROCESSED_PATH) -> DataFrame:
    """
    Hace los pasos de parseo y opcionalmente hace un archivo parquet para futuras lecturas
    """
    df = parse_transaction_date(df)
    df = validate_transaction_time(df)
    if parquet_path:
        write_partitioned_parquet(df, parquet_path)
    return df