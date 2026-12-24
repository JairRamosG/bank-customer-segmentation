import matplotlib.pyplot as plt
import numpy as np
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def plot_numeric_histograms(
    df: DataFrame,
    columns: list[str],
    *,
    bins: int = 30,
) -> None:
    for col_name in columns:
        vals = df.select(F.col(col_name).cast("double").alias("val")).filter(
            F.col("val").isNotNull() & ~F.isnan(F.col("val"))
        )

        low, high = vals.agg(F.min("val"), F.max("val")).first()
        if low is None or high is None or low == high:
            print(f"{col_name}: sin datos o sin varianza")
            continue

        low_f, high_f = float(low), float(high)
        width = (high_f - low_f) / bins
        edges = np.linspace(low_f, high_f, bins + 1)

        bin_expr = F.least(
            F.lit(bins - 1),
            F.greatest(
                F.lit(0),
                F.floor((F.col("val") - F.lit(low_f)) / F.lit(width)).cast("int"),
            ),
        )

        counts = [0] * bins
        for row in vals.withColumn("bin", bin_expr).groupBy("bin").count().collect():
            counts[row["bin"]] = row["count"]

        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.bar(
            edges[:-1],
            counts,
            width=np.diff(edges),
            align="edge",
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_title(f"{col_name} — histograma")
        ax.set_xlabel(col_name)
        ax.set_ylabel("frecuencia")
        plt.tight_layout()
        plt.show()