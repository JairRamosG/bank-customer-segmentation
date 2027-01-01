"""
Adquisición sintética de un canal de adquisición de los clientes
- organic
- referral
- paid
- social
- branch

Son suposiciónes y no son datos reales, y estas columnas se determiinan únicamente
con un hash de la columna CustomerID, no tocan las demás para evitar fuga de datos.
"""
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

SEED = 42

ACQUISITION_CHANNELS = (
    "ORGANIC",
    "REFERRAL",
    "PAID_SEARCH",
    "SOCIAL_MEDIA",
    "BRANCH"
)

CHANNEL_THRESHOLDS = (
    (35, "ORGANIC"),
    (55, "REFERRAL"),
    (75, "PAID_SEARCH"),
    (90, "SOCIAL_MEDIA"),
    (100, "BRANCH"),
)

CAMPAIGN_RATE_PERCENT = 30

SYNTHETIC_COLUMNS = (
    "synthetic_acq_channel",
    "synthetic_campaign_flag",
)

_CHANNEL_SALT = "acq_channel"
_CAMPAIGN_SALT = "acq_campaign"
_BUCKET_MOD = 100

def _validate_customer_id(df: DataFrame) -> None:
    """Falla rápido si CustomerID es nulo en vez de sesgar la asignación."""
    if df.filter(F.col("CustomerID").isNull()).limit(1).count() > 0:
        raise ValueError("CustomerID must not be null for synthetic acquisition")


def _bucket(customer_col: str, salt: str, seed: int) -> Column:
    """Devuelve una cubeta determinista de 0..99 para un cliente y una sal."""
    return F.pmod(
        F.xxhash64(F.col(customer_col), F.lit(salt), F.lit(seed)),
        F.lit(_BUCKET_MOD),
    )


def _channel_expression(bucket: Column) -> Column:
    """Mapea una cubeta de 0..99 a una etiqueta de canal ponderada."""
    expr = F.lit(CHANNEL_THRESHOLDS[-1][1])
    for upper_bound, label in reversed(CHANNEL_THRESHOLDS[:-1]):
        expr = F.when(bucket < upper_bound, F.lit(label)).otherwise(expr)
    return expr


def add_synthetic_acquisition(
    df: DataFrame,
    seed: int = SEED,
) -> DataFrame:
    """Agrega columnas sintéticas de adquisición marcadas según CustomerID.

    El mismo CustomerID y la misma semilla siempre producen los mismos valores
    de canal y campaña, sin importar el orden de las filas, el particionado ni
    las métricas previas. Lanza ValueError si algún CustomerID es nulo.
    """
    _validate_customer_id(df)
    channel_bucket = _bucket("CustomerID", _CHANNEL_SALT, seed)
    campaign_bucket = _bucket("CustomerID", _CAMPAIGN_SALT, seed)

    return df.withColumn(
        "synthetic_acq_channel", _channel_expression(channel_bucket)
    ).withColumn(
        "synthetic_campaign_flag",
        F.when(campaign_bucket < CAMPAIGN_RATE_PERCENT, F.lit(1))
        .otherwise(F.lit(0))
        .cast("int"),
    )