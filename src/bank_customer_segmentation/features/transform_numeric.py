"""Transformaciones para variables numéricas: log1p y escalado."""

from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

LOG_TRANSFORMS = (
    ("CustAccountBalance", "log_balance"),
    ("TransactionAmount", "log_amount"),
)
FEATURE_COLS = ("log_balance", "log_amount")

NUMERIC_RAW_COL = "numeric_raw"
NUMERIC_SCALED_COL = "numeric_scaled"


def add_log_features(df: DataFrame) -> DataFrame:
    """Agrega versiones logarítmicas, evita nulas y negativas."""
    for source, target in LOG_TRANSFORMS:
        value = F.col(source).cast("double")
        valid = value.isNotNull() & ~F.isnan(value) & (value >= 0)
        df = df.withColumn(
            target,
            F.when(valid, F.log1p(value)).otherwise(F.lit(None)).cast("double"),
        )
    return df


def filter_valid_features(
    df: DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
) -> DataFrame:
    """Elimina valores NaN o null de las columnas indicadas."""
    condition = F.lit(True)
    for name in feature_cols:
        condition = condition & F.col(name).isNotNull() & ~F.isnan(F.col(name))
    return df.filter(condition)


def numeric_scaler_stages(feature_cols: tuple[str, ...]):
    """Etapas VectorAssembler + StandardScaler para las numéricas."""
    assembler = VectorAssembler(
        inputCols=list(feature_cols), outputCol=NUMERIC_RAW_COL
    )
    scaler = StandardScaler(
        inputCol=NUMERIC_RAW_COL,
        outputCol=NUMERIC_SCALED_COL,
        withMean=True,
        withStd=True,
    )
    return [assembler, scaler]