"""K-means clustering y selección de k sobre clientes (cold start)."""

from dataclasses import dataclass
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans, KMeansModel
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import Window

from bank_customer_segmentation.features.transform_categoric import (
    GENDER_VEC_COL,
    LOCATION_VEC_COL,
    categorical_encoder_stages,
)
from bank_customer_segmentation.features.transform_dates import add_age, filter_valid_age
from bank_customer_segmentation.features.transform_numeric import (
    NUMERIC_SCALED_COL,
    add_log_features,
    filter_valid_features,
    numeric_scaler_stages,
)

SEED = 42
K_RANGE = (3, 4, 5, 6, 7, 8)
NUMERIC_FEATURES = ("log_balance", "log_amount", "age")
PREDICTION_COL = "prediction"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
PROFILES_PATH = str(PROJECT_ROOT / "data" / "gold" / "cluster_profiles")
MODEL_PATH = str(PROJECT_ROOT / "data" / "gold" / "kmeans_model")


def build_cluster_pipeline() -> Pipeline:
    """Compone numéricas escaladas + one-hot en un único Pipeline ML.

    Asume una entrada cuyo esquema no incluya ya las columnas intermedias
    (`numeric_raw`, `gender_idx`, ...).
    """
    stages = [
        *numeric_scaler_stages(NUMERIC_FEATURES),
        *categorical_encoder_stages(),
    ]
    assembler = VectorAssembler(
        inputCols=[NUMERIC_SCALED_COL, GENDER_VEC_COL, LOCATION_VEC_COL],
        outputCol="features",
    )
    return Pipeline(stages=[*stages, assembler])


def fit_kmeans(features_df: DataFrame, k: int, seed: int = SEED) -> KMeansModel:
    """Ajusta un KMeans reproducible sobre la columna ``features``."""
    km = KMeans(
        featuresCol="features",
        predictionCol=PREDICTION_COL,
        k=k,
        seed=seed,
        initMode="k-means||",
        maxIter=50,
    )
    return km.fit(features_df)


def silhouette_score(features_df: DataFrame, predictions_df: DataFrame) -> float:
    """Silueta del clustering: entre -1 y 1, más alto es mejor."""
    evaluator = ClusteringEvaluator(
        predictionCol=PREDICTION_COL,
        featuresCol="features",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )
    return evaluator.evaluate(predictions_df)


def select_k(
    features_df: DataFrame,
    k_range: tuple[int, ...] = K_RANGE,
    seed: int = SEED,
) -> DataFrame:
    """Silueta y costo (WSSSE) para cada k del rango."""
    rows = []
    for k in k_range:
        model = fit_kmeans(features_df, k, seed)
        preds = model.transform(features_df)
        rows.append(
            (k, silhouette_score(features_df, preds), model.summary.trainingCost)
        )
    return features_df.sparkSession.createDataFrame(
        rows, schema="k INT, silhouette DOUBLE, wssse DOUBLE"
    )


def _top_value(df: DataFrame, value_col: str, alias: str) -> DataFrame:
    """Moda aproximada (valor más frecuente) por clúster."""
    return (
        df.groupBy(PREDICTION_COL, value_col)
        .agg(F.count("*").alias("freq"))
        .withColumn(
            "rn",
            F.row_number().over(
                Window.partitionBy(PREDICTION_COL)
                .orderBy(F.desc("freq"), F.col(value_col).asc())
            ),
        )
        .filter(F.col("rn") == 1)
        .select(PREDICTION_COL, F.col(value_col).alias(alias))
    )


def build_cluster_profiles(predictions_df: DataFrame) -> DataFrame:
    """Perfiles descriptivos por clúster para gold_cluster_profiles."""
    total = predictions_df.count()
    stats = (
        predictions_df.groupBy(PREDICTION_COL)
        .agg(
            F.count("*").alias("customer_count"),
            F.percentile_approx("CustAccountBalance", 0.5).alias("median_balance"),
            F.percentile_approx("TransactionAmount", 0.5).alias("median_amount"),
            F.percentile_approx("age", 0.5).alias("median_age"),
        )
        .withColumn(
            "share_pct", F.round(F.col("customer_count") / F.lit(total) * 100, 2)
        )
    )
    top_location = _top_value(predictions_df, "CustLocation", "top_location")
    top_gender = _top_value(predictions_df, "CustGender", "top_gender")

    return (
        stats.join(top_location, PREDICTION_COL, "left")
        .join(top_gender, PREDICTION_COL, "left")
        .withColumnRenamed(PREDICTION_COL, "cluster_id")
        .orderBy("cluster_id")
    )


@dataclass
class KMeansResult:
    features: DataFrame
    metrics: DataFrame
    best_k: int
    model: KMeansModel
    predictions: DataFrame
    profiles: DataFrame


def run_kmeans(
    features_df: DataFrame,
    k_range: tuple[int, ...] = K_RANGE,
    seed: int = SEED,
) -> KMeansResult:
    """Flujo completo: preprocesado → selección de k → ajuste → perfiles."""
    numeric = filter_valid_features(add_log_features(features_df))
    valid = filter_valid_age(add_age(numeric))
    # Cache para que select_k (uno por k) y los perfiles no re-ejecuten el pipeline.
    vectorized = build_cluster_pipeline().fit(valid).transform(valid).cache()

    metrics = select_k(vectorized, k_range, seed)
    # best_k es solo un default (máx. silueta): validar contra el codo WSSSE
    # y los perfiles antes de fijar el corte final.
    best_k = metrics.orderBy(F.desc("silhouette")).first()["k"]
    model = fit_kmeans(vectorized, best_k, seed)
    predictions = model.transform(vectorized).cache()
    profiles = build_cluster_profiles(predictions)

    return KMeansResult(vectorized, metrics, best_k, model, predictions, profiles)


def write_profiles(
        profiles: DataFrame,
        path: str = PROFILES_PATH
        ) -> None:
    """Persiste los perfiles en Parquet ,la vista SQL la crea el issue #13)."""
    profiles.write.partitionBy("cluster_id").mode("overwrite").parquet(path)