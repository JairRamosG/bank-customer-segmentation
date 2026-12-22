"""Esquema de datos para la segmentación de clientes bancarios"""

from pyspark.sql.types import(
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
)

TRANSACTIONS_SCHEMA = StructType(
    [
        StructField("TransactionID", StringType(), True),
        StructField("CustomerID", StringType(), True),
        StructField("CustomerDOB", StringType(), True),
        StructField("CustGender", StringType(), True),
        StructField("CustLocation", StringType(), True),
        StructField("CustAccountBalance", DoubleType(), True),
        StructField("TransactionDate", StringType(), True),
        StructField("TransactionTime", IntegerType(), True),
        StructField("TransactionAmount", DoubleType(), True),
    ]
)