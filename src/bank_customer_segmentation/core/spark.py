"Fabrica de inicio de sesion de spark"

from pyspark.sql import SparkSession

def get_spark_session(
        app_name: str = "bank_customer_segmentation",
        **config : str
    ) -> SparkSession:
    """
    Crea o reusa una sesion local de spark

        Sensible defaults for local development and tests:
    - ``local[*]`` uses every available core.
    - ``spark.sql.shuffle.partitions=4`` avoids 200 empty partitions locally.
    - ``spark.ui.enabled=false`` skips the port-4040 UI (override with
    ``get_spark_session(spark.ui.enabled="true")`` if you need it).
    """

    builder = SparkSession.builder.appName(app_name).master("local[*]")

    defaults = {
        "spark.sql.shuffle.partitions": "4",
        "spark.ui.enabled": "false",
    }

    for key, value in  {**defaults, **config}.items():
        builder = builder.config(key, value)

    return builder.getOrCreate()