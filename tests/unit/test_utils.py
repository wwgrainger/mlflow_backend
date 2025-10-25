import json
import subprocess
from unittest.mock import patch

import numpy as np
import pytest

from mlflow_backend_utils.utils import (
    is_docker_available,
    np_to_triton_dtype,
    parse_mlflow_signature,
    parse_mlflow_signature_value,
)


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"type": "string"}, (None, "STRING", [-1], 0)),
        (
            {"type": "tensor", "tensor-spec": {"dtype": "float32", "shape": [-1, 3, 224, 224]}},
            (None, "FP32", [3, 224, 224], -1),
        ),
        ({"type": "tensor", "tensor-spec": {"dtype": "float32", "shape": [-1, 1000]}}, (None, "FP32", [1000], -1)),
        ({"type": "tensor", "tensor-spec": {"dtype": "object", "shape": [-1]}}, (None, "STRING", [-1], 0)),
        ({"type": "tensor", "tensor-spec": {"dtype": "int64", "shape": [-1, 6]}}, (None, "INT64", [6], -1)),
        ({"type": "string", "name": "input", "required": True}, ("input", "STRING", [-1], 0)),
        ({"type": "integer", "name": "topk", "required": True}, ("topk", "INT32", [-1], 0)),
        ({"type": "float", "name": "predict_probs", "required": True}, ("predict_probs", "FP32", [-1], 0)),
    ],
)
def test_parse_mlflow_signature_value(value, expected):
    assert parse_mlflow_signature_value(value) == expected


def test_parse_simple_mlflow_signature():
    input_sig = {"type": "tensor", "tensor-spec": {"dtype": "float32", "shape": [-1, 3, 224, 224]}}
    output_sig = {"type": "tensor", "tensor-spec": {"dtype": "float32", "shape": [-1, 1000]}}
    batch_size, inputs, outputs = parse_mlflow_signature(
        {"signature": {"inputs": json.dumps([input_sig]), "outputs": json.dumps([output_sig])}}
    )
    assert batch_size == -1
    assert inputs == {"input0": ("FP32", [3, 224, 224], -1)}
    assert outputs == {"output0": ("FP32", [1000], -1)}


def test_parse_mlflow_signature_with_batch_size_change():
    input_sig = {"type": "tensor", "tensor-spec": {"dtype": "object", "shape": [-1]}}
    output_sig = {"type": "tensor", "tensor-spec": {"dtype": "int64", "shape": [-1, 6]}}
    batch_size, inputs, outputs = parse_mlflow_signature(
        {"signature": {"inputs": json.dumps([input_sig]), "outputs": json.dumps([output_sig])}}
    )
    assert batch_size == 0
    assert inputs == {"input0": ("STRING", [-1], 0)}
    assert outputs == {"output0": ("INT64", [-1, 6], 0)}


def test_parse_mlflow_signature_with_compatible_batch_sizes():
    input_sig = {"type": "tensor", "tensor-spec": {"dtype": "object", "shape": [1, 100]}}
    output_sig = {"type": "tensor", "tensor-spec": {"dtype": "int64", "shape": [-1, 6]}}
    batch_size, inputs, outputs = parse_mlflow_signature(
        {"signature": {"inputs": json.dumps([input_sig]), "outputs": json.dumps([output_sig])}}
    )
    assert batch_size == 1
    assert inputs == {"input0": ("STRING", [100], 1)}
    assert outputs == {"output0": ("INT64", [6], 1)}


def test_parse_mlflow_signature_with_compatible_normal_batch_sizes():
    input_sig = {"type": "tensor", "tensor-spec": {"dtype": "object", "shape": [1, 100]}}
    output_sig = {"type": "tensor", "tensor-spec": {"dtype": "int64", "shape": [2, 6]}}
    batch_size, inputs, outputs = parse_mlflow_signature(
        {"signature": {"inputs": json.dumps([input_sig]), "outputs": json.dumps([output_sig])}}
    )
    assert batch_size == 1
    assert inputs == {"input0": ("STRING", [100], 1)}
    assert outputs == {"output0": ("INT64", [6], 1)}


def test_np_to_triton_dtype():
    assert np_to_triton_dtype(np.float32) == "FP32"
    assert np_to_triton_dtype(np.int16) == "INT16"
    assert np_to_triton_dtype(np.object_) is "BYTES"


@patch("mlflow_backend_utils.conda_pack_utils.shutil.which", return_value=None)
def test_is_docker_available_no_docker(mock_which):
    result, message = is_docker_available(cache="miss1")
    assert not result
    assert message == "Docker command not found. Please install Docker to build conda pack in a Docker environment."


@patch("mlflow_backend_utils.conda_pack_utils.shutil.which", return_value="/usr/bin/docker")
@patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, "docker ps", stderr="Docker not running"))
def test_is_docker_available_docker_not_running(mock_run, mock_which):
    result, message = is_docker_available(cache="miss2")
    assert not result
    assert message == "Docker is not running or not accessible. Error: Docker not running"


@patch("mlflow_backend_utils.conda_pack_utils.shutil.which", return_value="/usr/bin/docker")
@patch("subprocess.run", return_value=subprocess.CompletedProcess(args=["docker", "ps"], returncode=0))
def test_is_docker_available_success(mock_run, mock_which):
    result, message = is_docker_available(cache="miss3")
    assert result
    assert message == "Docker is available and can run commands."
