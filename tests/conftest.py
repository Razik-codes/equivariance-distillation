import pytest

from equidistill import train as train_module  # sets CUBLAS_WORKSPACE_CONFIG first


@pytest.fixture(scope="session", autouse=True)
def ieee_fp32_numerics():
    train_module.set_numerics()
