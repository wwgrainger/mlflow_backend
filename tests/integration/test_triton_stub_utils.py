from unittest.mock import patch

from mlflow_backend_utils.triton_stub_utils import (
    build_triton_stub_docker,
    build_triton_stub_kubernetes,
)


def test_build_triton_stub_docker(tmp_path):
    output_path = tmp_path / "triton_python_backend_stub"

    # Test with a valid Python version and Triton version
    build_triton_stub_docker(
        python_version="3.13",
        triton_version="r25.08",
        output_path=output_path,
        conda_channel="conda-forge",
    )

    # Check if the stub file was created
    assert output_path.exists()


def test_build_triton_stub_kubernetes(tmp_path, s3_bucket, monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "http://localhost:30566")
    build_triton_stub_kubernetes(
        python_version="3.13",
        triton_version="r25.08",
        output_path=tmp_path / "triton_python_backend_stub_kubernetes",
        conda_channel="conda-forge",
        k8s_shared_s3_path=f"s3://{s3_bucket}/triton_python_backend_stub_kubernetes",
        k8s_s3_endpoint_url="http://localstack:4566",
        k8s_aws_region="us-east-2",
        k8s_aws_access_key_id="some-key-id",
        k8s_aws_secret_access_key="some-access-key",
    )

    assert (tmp_path / "triton_python_backend_stub_kubernetes").exists()
