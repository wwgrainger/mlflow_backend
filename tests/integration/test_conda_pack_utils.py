import platform

import pytest

from mlflow_backend_utils.conda_pack_utils import (
    build_conda_pack_docker,
    build_conda_pack_local,
    can_build_conda_pack_local,
)


@pytest.mark.skipif(platform.system() == "Darwin", reason="Can't build conda pack on macOS")
def test_can_build_conda_pack_local():
    assert can_build_conda_pack_local(None) == (
        True,
        "Local environment can build conda pack without platform restrictions.",
    )


@pytest.mark.skipif(platform.system() == "Darwin", reason="Can't build conda pack on macOS")
def test_build_conda_pack_local(tmp_path):
    requirements_file = tmp_path / "requirements.txt"
    requirements_file.write_text("requests\npandas\n")
    build_conda_pack_local(
        python_version="3.10",
        requirements=requirements_file,
        output_path=tmp_path / "conda-pack.tar.gz",
    )

    assert (tmp_path / "conda-pack.tar.gz").exists()


def test_build_conda_pack_docker(tmp_path):
    requirements_file = tmp_path / "requirements.txt"
    requirements_file.write_text("requests\npandas\n")

    build_conda_pack_docker(
        python_version="3.10",
        requirements=requirements_file,
        output_path=tmp_path / "conda-pack.tar.gz",
    )

    assert (tmp_path / "conda-pack.tar.gz").exists()


def test_build_conda_pack_docker_gcc(tmp_path):
    requirements_file = tmp_path / "requirements.txt"
    requirements_file.write_text("numpy==1.26.4\n")

    build_conda_pack_docker(
        python_version="3.13",
        requirements=requirements_file,
        output_path=tmp_path / "conda-pack.tar.gz",
    )

    assert (tmp_path / "conda-pack.tar.gz").exists()
