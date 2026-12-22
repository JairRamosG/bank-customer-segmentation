"""Ingesta, Validación y Log: Lee el CSV y valida unicos en TransactionID"""

import logging

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count 

from bank_customer_segmentation.core.spark import get_spark_session
from bank_customer_segmentation.data.schema import TRANSACTIONS_SCHEMA

logger = logging.getLogger(__name__)

RAW_TRANSACTIONS_PATH = "data/raw/bank_transactions.csv"

def read_transactions(path: str = RAW_TRANSACTIONS_PATH, spark = None) -> DataFrame:
    """
    Leer las transacciónes aplicando el esquema explicito
    """
    spark = spark or get_spark_session()
    return spark.read.option("header", True).schema(TRANSACTIONS_SCHEMA).csv(path)

def find_duplicates(df: DataFrame) -> DataFrame:
    """
    Encuentra transacciónes que aparecen mas de una vez
    """
    return(
        df.groupBy("TransactionID")
        .agg(count("*").alias("occurrences"))
        .filter(col("occurrences") > 1)
    )

def log_ingestion_summary(df: DataFrame) -> dict:
    """
    Log del total de filas y transacciónes duplicadas 
    """
    total_rows = df.count()
    duplicated_ids = find_duplicates(df).count()
    logger.info(f"Total rows: {total_rows}")
    logger.info(f"Duplicated Transactions: {duplicated_ids}")
    return {
        "total_rows":  total_rows,
        "duplicated_transactions": duplicated_ids,
        }
