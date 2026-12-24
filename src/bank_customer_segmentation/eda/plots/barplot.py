from typing import Optional
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def plot_categorical_bar(
    df: DataFrame,
    col_name: str,
    *,
    top_n: Optional[int] = None,
    order_by_count: bool = True,
    dropna: bool = False,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    rotate_xticks: int = 0,
    show: bool = True,
) -> pd.DataFrame:
    """Grafica la distribución de una columna categórica de un DataFrame de PySpark."""
    if col_name not in df.columns:
        raise ValueError(f"La columna '{col_name}' no existe en el DataFrame.")

    grouped = df.groupBy(col_name).count()
    if dropna:
        grouped = grouped.filter(F.col(col_name).isNotNull())

    if order_by_count:
        grouped = grouped.orderBy(F.desc("count"))

    if top_n is not None:
        grouped = grouped.limit(top_n)

    data = grouped.toPandas()
    if data.empty:
        raise ValueError(f"No hay datos para graficar en '{col_name}'.")

    # Evita problemas de Seaborn con categorías nulas en Pandas
    data[col_name] = data[col_name].fillna("NULL").astype(str)

    created_fig = False
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
        created_fig = True

    order = data[col_name].tolist() if order_by_count else None
    sns.barplot(data=data, x=col_name, y="count", order=order, ax=ax)

    ax.set_title(title or f"{col_name} — distribución")
    if rotate_xticks:
        ax.tick_params(axis="x", rotation=rotate_xticks)

    if created_fig:
        plt.tight_layout()
    if show:
        plt.show()

    return data