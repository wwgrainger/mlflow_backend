from mlflow_backend_utils.utils import is_docker_available


def test_is_docker_available():
    assert is_docker_available() == (True, "Docker is available and can run commands.")
