import json
from pathlib import Path

import mlflow
import pytest
import yaml
from triton_python_backend_utils import (
    InferenceRequest,
    Tensor,
    get_output_tensor_by_name,
)

from mlflow_backend.model import TritonPythonModel
from mlflow_backend_utils.utils import parse_mlflow_signature
from tests.e2e.model_catalog import ALL_MODELS, TestModel


@pytest.mark.parametrize("model", ALL_MODELS)
def test_model(model: TestModel, tmp_path):
    model_uri = model.get_or_create_mlflow_model()
    version = model_uri.split("/")[-1]

    dst_path = tmp_path.joinpath(version).as_posix()
    mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=dst_path)

    with open(Path(dst_path).joinpath("MLmodel")) as f:
        mlflow_config = yaml.safe_load(f)

    bs, inputs, outputs = parse_mlflow_signature(mlflow_config)

    config = {
        "input": [{"name": k, "data_type": f"TYPE_{v[0]}", "dims": v[1]} for k, v in inputs.items()],
        "output": [{"name": k, "data_type": f"TYPE_{v[0]}", "dims": v[1]} for k, v in outputs.items()],
    }

    python_model = TritonPythonModel()
    python_model.initialize(
        args={
            "model_config": json.dumps(config),
            "model_repository": tmp_path,
            "model_version": str(version),
        }
    )
    results = python_model.execute(
        [
            InferenceRequest([Tensor(k, v) for k, v in model.input_examples[i].items()])
            for i in range(len(model.input_examples))
        ]
    )
    if not model.skip_output_check:
        for i, result in enumerate(results):
            for k, v in model.output_examples[i].items():
                assert model.array_approx_equal(get_output_tensor_by_name(result, k).as_numpy(), v)
