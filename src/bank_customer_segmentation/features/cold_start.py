"""
Split temporal para obtener solo la primera interacción de cada cliente
"""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


# Fecha verificada en el notebook de pruebas
CUTOFF_DATE = "2016-09-01"

def split_by_cutoff(
        df: DataFrame,
        cutoff_date: str = CUTOFF_DATE
        ) -> tuple[DataFrame, DataFrame]:
    """
    Separa el dataframe en antes y despues del cutoff
    """

    cutoff = F.to_date(F.lit(cutoff_date))
    window = df.filter(F.col("tx_date") < cutoff)
    holdout = df.filter(F.col("tx_date") >= cutoff)
    return window, holdout

def first_interaction(df: DataFrame) -> DataFrame:
    """
    Agrupar por solamente la primera interacción de los clientes
    """

    order = Window.partitionBy("CustomerID").orderBy(
        F.col("tx_date").asc_nulls_last(),
        F.col("TransactionTime").asc_nulls_last(),
        F.col("TransactionID").asc_nulls_last()
    )
    return df.withColumn("tx_rank", F.row_number().over(order))

def build_cold_start_windows(
        df: DataFrame,
        cutoff_date: str = CUTOFF_DATE
        ) -> tuple[DataFrame, DataFrame]:
    """
    Separa en dos dataframes por la ventana del cutoff
    Pone una columna de ranking de interacción por usuario
    Filtra solo por las primeras interacciónes
    """

    window, holdout = split_by_cutoff(df)
    ranked = first_interaction(window)
    features = ranked.filter(F.col("tx_rank") == 1).drop("tx_rank")
    return features, holdout


