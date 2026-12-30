"""
Transormaciónes log1p para numpericas y el pipeline
"""

from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

LOG_TRANSFORMS = (
    ("CustAccountBalance", "log_balance"),
    ("TransactionAmount", "log_amount")
)
FEATURE_COLS = ("log_balance", "log_amount")
RAW_VECTOR_COL = "features_raw"
SCALED_VECTOR_COL = "features"

def add_log_features(df: DataFrame) -> DataFrame:
    """
    Agrega versiones logaritmicas, evita nulas y negativas, lo castea también
    """
    for source, target in LOG_TRANSFORMS:
        value = F.col(source).cast("double")
        valid = value.isNotNull() & ~F.isnan(value) & (value >= 0) # bandera
        df = df.withColumn(
            target,
            F.when(valid, F.round(F.log1p(value),4)).otherwise(F.lit(None)).cast("double")
        )
    return df
