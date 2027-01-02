"""Tests for categorical one-hot encoding stages."""

from pyspark.ml import Pipeline

from bank_customer_segmentation.features.transform_categoric import (
    GENDER_VEC_COL,
    LOCATION_VEC_COL,
    categorical_encoder_stages,
)

SCHEMA = "CustGender STRING, CustLocation STRING"


def test_encoder_stages_produce_dropped_one_hot(spark):
    df = spark.createDataFrame(
        [("M", "MUMBAI"), ("F", "DELHI"), ("M", "DELHI")],
        schema=SCHEMA,
    )
    model = Pipeline(stages=categorical_encoder_stages()).fit(df)
    rows = model.transform(df).select(GENDER_VEC_COL, LOCATION_VEC_COL).collect()

    gender_sizes = {len(r[GENDER_VEC_COL].toArray().tolist()) for r in rows}
    location_sizes = {len(r[LOCATION_VEC_COL].toArray().tolist()) for r in rows}

    # handleInvalid="keep" reserva __unknown + dropLast=True -> 2 columnas por variable
    assert gender_sizes == {2}
    assert location_sizes == {2}


def test_encoder_handles_unseen_labels(spark):
    train = spark.createDataFrame([("M", "MUMBAI")], schema=SCHEMA)
    test = spark.createDataFrame([("X", "NOWHERE")], schema=SCHEMA)
    model = Pipeline(stages=categorical_encoder_stages()).fit(train)
    row = model.transform(test).select(GENDER_VEC_COL, LOCATION_VEC_COL).collect()[0]

    # handleInvalid="keep" + dropLast: con 1 categoría de train, tamaño = 1;
    # la categoría nueva cae en el slot reservado (vector cero), sin fallar.
    assert row[GENDER_VEC_COL].toArray().tolist() == [0.0]
    assert row[LOCATION_VEC_COL].toArray().tolist() == [0.0]