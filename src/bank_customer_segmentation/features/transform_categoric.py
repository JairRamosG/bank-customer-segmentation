"""Codificación de variables categóricas para el modelado (one-hot)."""

from pyspark.ml.feature import OneHotEncoder, StringIndexer

# Nombres para nuevas columnas que crea el proceso de codificación
GENDER_IDX_COL = "gender_idx"
GENDER_VEC_COL = "gender_vec"
LOCATION_IDX_COL = "location_idx"
LOCATION_VEC_COL = "location_vec"


def categorical_encoder_stages(
    gender_col: str = "CustGender",
    location_col: str = "CustLocation",
):
    """Etapas StringIndexer + OneHotEncoder para género y ubicación."""
    gender_indexer = StringIndexer(
        inputCol=gender_col, outputCol=GENDER_IDX_COL, handleInvalid="keep"
    )
    gender_encoder = OneHotEncoder(inputCol=GENDER_IDX_COL, outputCol=GENDER_VEC_COL)
    
    
    location_indexer = StringIndexer(
        inputCol=location_col, outputCol=LOCATION_IDX_COL, handleInvalid="keep"
    )
    location_encoder = OneHotEncoder(
        inputCol=LOCATION_IDX_COL, outputCol=LOCATION_VEC_COL
    )
    return [gender_indexer, gender_encoder,
            location_indexer, location_encoder]