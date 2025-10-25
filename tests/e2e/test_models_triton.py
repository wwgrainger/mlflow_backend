import numpy as np
import pytest
from tritonclient.http import InferenceServerClient, InferInput
from tritonclient.utils import np_to_triton_dtype

from tests.e2e.model_catalog import TRITON_MODELS, TestModel


@pytest.mark.parametrize("model", TRITON_MODELS)
def test_model(model: TestModel):
    client = InferenceServerClient("localhost:8000")

    for i in range(len(model.input_examples)):
        inputs = list()
        for k, v in model.input_examples[i].items():
            inputs.append(InferInput(k, list(v.shape), np_to_triton_dtype(v.dtype)))
            inputs[-1].set_data_from_numpy(v)

        response = client.infer(model.model_name, inputs)

        if not model.skip_output_check:
            output_examples = model.output_examples_triton if model.output_examples_triton else model.output_examples

            for k, v in output_examples[i].items():
                if v.dtype == object:
                    v = np.vectorize(lambda x: x.encode())(v).astype(object)
                assert model.array_approx_equal(response.as_numpy(k), v)
