"""Ajustes compartidos de la suite de pruebas para pytest."""

import pytest

from bank_customer_segmentation.core.spark import get_spark_session


@pytest.fixture(scope="session")
def spark():
    """One SparkSession for the entire test session (fast)."""
    session = get_spark_session(app_name="bank-customer-segmentation-test")
    yield session
    session.stop()