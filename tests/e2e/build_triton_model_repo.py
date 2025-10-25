import os
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow
import yaml

from mlflow_backend_utils.sdk import build_conda_pack, build_config, build_triton_stub
from tests.e2e.model_catalog import TRITON_MODELS

REPO_DIR = Path(__file__).parents[2].joinpath("triton-repo")
CONDA_CHANNEL = os.environ.get("CONDA_CHANNEL", "conda-forge")

if __name__ == "__main__":
    with tempfile.NamedTemporaryFile(delete=False) as stub_file:
        build_triton_stub(
            python_version=f"3.{sys.version_info.minor}",
            triton_version="r25.08",
            output_path=stub_file.name,
            conda_channel=CONDA_CHANNEL,
        )

    for model in TRITON_MODELS:
        print(f"Building model {model.model_name}...")
        model_uri = model.get_or_create_mlflow_model()
        version = model_uri.split("/")[-1]

        model_path = REPO_DIR.joinpath(model.model_name)
        model_version_path = model_path.joinpath(version)
        mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=model_version_path.as_posix())

        with open(model_version_path.joinpath("python_env.yaml")) as f:
            py_env = yaml.safe_load(f)

        conda_pack_path = model_path.joinpath("conda-pack.tar.gz")
        build_conda_pack(
            python_version=py_env["python"],
            requirements=model_version_path.joinpath("requirements.txt"),
            output_path=conda_pack_path,
            conda_channel=CONDA_CHANNEL,
        )

        config = build_config(
            model_path=model_version_path,
            conda_pack_path=conda_pack_path,
        )
        with open(model_path.joinpath("config.pbtxt"), "w") as f:
            f.write(config)

        if sys.version_info.minor != 10:
            shutil.copy(stub_file.name, model_path.joinpath("triton_python_backend_stub"))
