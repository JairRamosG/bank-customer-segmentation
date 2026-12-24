from __future__ import annotations

import matplotlib.pyplot as plt
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def plot_boxplots(
    df: DataFrame,
    columns: list[str],
    *,
    factor: float = 1.5,
    relative_error: float = 0.01,
    sample_fraction: float = 0.2,
    seed: int = 42,
    show_fliers: bool = True,
) -> None:
    """Dibuja un boxplot clásico por columna usando bigotes Tukey/IQR calculados en Spark."""
    for col_name in columns:
        q1, med, q3 = df.approxQuantile(col_name, [0.25, 0.5, 0.75], relative_error)
        q1_f, med_f, q3_f = float(q1), float(med), float(q3)
        iqr = q3_f - q1_f
        whislo = q1_f - factor * iqr
        whishi = q3_f + factor * iqr

        # Muestreo solo para pintar puntos atípicos sin saturar el Driver
        fliers = []
        if show_fliers:
            fliers = (
                df.select(F.col(col_name).cast("double").alias("val"))
                .filter(
                    F.col("val").isNotNull()
                    & ~F.isnan(F.col("val"))
                    & ((F.col("val") < F.lit(whislo)) | (F.col("val") > F.lit(whishi)))
                )
                .sample(withReplacement=False, fraction=sample_fraction, seed=seed)
                .toPandas()["val"]
                .tolist()
            )

        # bxp espera estadísticas precalculadas: caja Q1-Q3, mediana y bigotes IQR
        stats = [
            {
                "label": col_name,
                "med": med_f,
                "q1": q1_f,
                "q3": q3_f,
                "whislo": whislo,
                "whishi": whishi,
                "fliers": fliers,
            }
        ]

        fig, ax = plt.subplots(figsize=(8, 2.8))
        ax.bxp(
            stats,
            vert=False,
            showfliers=show_fliers,
            patch_artist=True,
            boxprops={"facecolor": "tab:blue", "alpha": 0.65},
            medianprops={"color": "black", "linewidth": 1.8},
            flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "tab:red", "alpha": 0.35},
        )
        ax.set_title(f"{col_name} — boxplot (IQR)")
        ax.set_xlabel(col_name)
        plt.tight_layout()
        plt.show()