import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

import mlflow
import numpy as np
import onnx
import pandas as pd
import torch
from efficientnet_pytorch import EfficientNet
from mlflow import __version__ as mlflow_version
from mlflow.models import ModelSignature, infer_signature
from mlflow.types.schema import ColSpec, Schema, TensorSpec
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

REPO_DIR = Path(__file__).parents[2]
PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"


def _tracking_uri():
    return f"file:{REPO_DIR.absolute()}/mlruns/{PYTHON_VERSION}/{mlflow_version}"


@dataclass
class TestModel:
    model_name: str
    input_examples: list[dict[str, np.ndarray]]
    output_examples: list[dict[str, np.ndarray]]
    output_examples_triton: list[dict[str, np.ndarray]] | None = None
    skip_output_check: bool = False
    expected_version: str = "1"

    @classmethod
    def create_model(cls) -> tuple[mlflow.ActiveRun, str]:
        pass

    @classmethod
    def get_or_create_mlflow_model(cls):
        mlflow.set_tracking_uri(_tracking_uri())

        try:
            mlflow.models.get_model_info(f"models:/{cls.model_name}/{cls.expected_version}")
            return f"models:/{cls.model_name}/{cls.expected_version}"
        except mlflow.MlflowException as e:
            mlflow.set_experiment(experiment_name=f"/test-models/{cls.model_name}")
            run, artifact_path = cls.create_model()

            result = mlflow.register_model(f"runs:/{run.info.run_id}/{artifact_path}", cls.model_name)
            return f"models:/{result.name}/{result.version}"

    @staticmethod
    def array_approx_equal(x: np.array, y: np.array):
        if x.dtype == object:
            return np.array_equal(x, y)
        else:
            return np.all(np.isclose(x, y))


class ToUpperModel(TestModel):
    model_name = "mlflow_toupper_model"
    input_examples = [
        {"input0": np.array([b"my", b"strings"], dtype=object)},
        {"input0": np.array([b"my", b"other", b"strings"], dtype=object)},
    ]
    output_examples = [
        {"output0": np.array(["MY", "STRINGS"], dtype=object)},
        {"output0": np.array(["MY", "OTHER", "STRINGS"], dtype=object)},
    ]

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def predict(self, context, model_input: List[str], params=None) -> List[str]:
                return [i.upper() for i in model_input]

        model = Model()
        with mlflow.start_run() as run:
            mlflow.pyfunc.log_model("pyfunc-model", python_model=model, input_example=["hello", "world"])
        return run, "pyfunc-model"


class PyFuncTensorModel(TestModel):
    model_name = "mlflow_pyfunc_tensor_outputs"
    input_examples = [
        {"a": np.array([1, 2, 3], dtype=np.int64), "b": np.array([4, 5, 6], dtype=np.int64)},
        {"a": np.array([7, 8, 9], dtype=np.int64), "b": np.array([10, 11, 12], dtype=np.int64)},
    ]
    output_examples = [
        {"a": np.array([1, 2, 3], dtype=np.int64), "b": np.array([4, 5, 6], dtype=np.int64)},
        {"a": np.array([7, 8, 9], dtype=np.int64), "b": np.array([10, 11, 12], dtype=np.int64)},
    ]

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def predict(self, context, model_input: dict[str, list[int]], params=None) -> dict[str, torch.Tensor]:
                return {
                    "a": torch.tensor(model_input["a"]),
                    "b": torch.tensor(model_input["b"]),
                }

        model = Model()
        input_example = pd.DataFrame({"a": [1, 3], "b": [2, 4]})
        signature = ModelSignature(
            Schema([TensorSpec(np.dtype(np.int64), (-1,), name="a"), TensorSpec(np.dtype(np.int64), (-1,), name="b")]),
            Schema([TensorSpec(np.dtype(np.int64), (-1,), name="a"), TensorSpec(np.dtype(np.int64), (-1,), name="b")]),
        )
        with mlflow.start_run() as run:
            mlflow.pyfunc.log_model("pyfunc-model", python_model=model, input_example=input_example, signature=signature)
        return run, "pyfunc-model"


class ToUpperPandasModel(TestModel):
    model_name = "mlflow_toupper_model_pandas"
    input_examples = [
        {"text": np.array([b"my string0", b"my string1"], dtype=object)},
        {"text": np.array([b"my string2", b"my string3"], dtype=object)},
    ]
    output_examples = [
        {"text": np.array(["MY STRING0", "MY STRING1"], dtype=object)},
        {"text": np.array(["MY STRING2", "MY STRING3"], dtype=object)},
    ]

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
                return model_input["text"].str.upper()

        model = Model()
        with mlflow.start_run() as run:
            input_example = pd.DataFrame({"text": ["hello", "world"]})

            signature = infer_signature(input_example, model.predict(None, input_example))
            mlflow.pyfunc.log_model("pyfunc-model", python_model=model, signature=signature)
        return run, "pyfunc-model"


class EffnetModel(TestModel):
    model_name = "mlflow_effnet_model"
    input_examples = [
        {"input0": np.random.rand(2, 3, 224, 224).astype(np.float32)},
        {"input0": np.random.rand(2, 3, 224, 224).astype(np.float32)},
    ]
    skip_output_check = True

    @classmethod
    def create_model(cls):
        model = EfficientNet.from_pretrained("efficientnet-b0")
        model = model.eval()
        with mlflow.start_run() as run:
            mlflow.pytorch.log_model(
                model, "pytorch-model", input_example=np.random.rand(1, 3, 224, 224).astype(np.float32)
            )

        return run, "pytorch-model"


class CombineModel(TestModel):
    model_name = "mlflow_combine_model"
    input_examples = [
        {"a": np.array([b"one", b"three"], dtype=object), "b": np.array([1, 3], dtype=np.int64)},
        {"a": np.array([b"two", b"four"], dtype=object), "b": np.array([2, 4], dtype=np.int64)},
    ]
    output_examples = [
        {"output0": np.array(["one1", "three3"], dtype=object)},
        {"output0": np.array(["two2", "four4"], dtype=object)},
    ]

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def predict(self, context, model_input: pd.DataFrame, params=None):
                """Combine two columns"""
                return model_input["a"] + model_input["b"].astype(str)

        model = Model()
        input_example = pd.DataFrame({"a": ["one", "three"], "b": [2, 0]})
        signature = infer_signature(input_example, model.predict(None, input_example))
        with mlflow.start_run() as run:
            mlflow.pyfunc.log_model("pyfunc-model", python_model=model, input_example=input_example, signature=signature)
        return run, "pyfunc-model"


class AddSubModel(TestModel):
    model_name = "mlflow_add_sub_model"
    input_examples = [
        {"a": np.array([1, 2, 3], dtype=np.int64), "b": np.array([4, 5, 6], dtype=np.int64)},
        {"a": np.array([7, 8, 9], dtype=np.int64), "b": np.array([10, 11, 12], dtype=np.int64)},
    ]
    output_examples = [
        {"add": np.array([5, 7, 9], dtype=np.int64), "sub": np.array([-3, -3, -3], dtype=np.int64)},
        {"add": np.array([17, 19, 21], dtype=np.int64), "sub": np.array([-3, -3, -3], dtype=np.int64)},
    ]

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def predict(self, context, model_input: pd.DataFrame, params=None):
                """Combine two columns"""
                return pd.DataFrame(
                    {"add": model_input["a"] + model_input["b"], "sub": model_input["a"] - model_input["b"]}
                )

        model = Model()
        input_example = pd.DataFrame({"a": [1, 3], "b": [2, 4]})
        signature = infer_signature(input_example, model.predict(None, input_example))
        with mlflow.start_run() as run:
            mlflow.pyfunc.log_model("pyfunc-model", python_model=model, input_example=input_example, signature=signature)
        return run, "pyfunc-model"


class ONNXAddSubModel(TestModel):
    model_name = "mlflow_onnx_add_sub_model"
    input_examples = [
        {"a": np.array([1, 2], dtype=np.float64), "b": np.array([4, 5], dtype=np.float64)},
        {"a": np.array([7, 8], dtype=np.float64), "b": np.array([10, 11], dtype=np.float64)},
    ]
    output_examples = [
        {"add": np.array([5, 7], dtype=np.float64), "sub": np.array([-3, -3], dtype=np.float64)},
        {"add": np.array([17, 19], dtype=np.float64), "sub": np.array([-3, -3], dtype=np.float64)},
    ]

    @classmethod
    def create_model(cls):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return {
                    "add": a + b,
                    "sub": a - b,
                }

        tmpfile = Path(tempfile.mktemp(suffix=".onnx"))
        model = Model()
        torch.onnx.export(
            model,
            (torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0])),
            tmpfile.as_posix(),
            input_names=["a", "b"],
            output_names=["add", "sub"],
        )
        input_example = {"a": np.array([1.0, 2.0]), "b": np.array([2.0, 4.0])}
        signature = infer_signature(input_example, model.forward(**input_example))
        model = onnx.load_model(tmpfile.as_posix())
        with mlflow.start_run() as run:
            mlflow.onnx.log_model(model, "onnx-model", input_example=input_example, signature=signature)
        return run, "onnx-model"


class MultiDimInputsModel(TestModel):
    model_name = "mlflow_pyfunc_multi_dim_inputs"
    input_examples = [
        {
            "input1": np.random.rand(2, 3, 224, 224).astype(np.float32),
            "input2": np.random.rand(2, 3, 224, 224).astype(np.float32),
        },
        {
            "input1": np.random.rand(2, 3, 224, 224).astype(np.float32),
            "input2": np.random.rand(2, 3, 224, 224).astype(np.float32),
        },
    ]
    skip_output_check = True

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def predict(self, context, model_input: dict[str, np.ndarray], params=None):
                return model_input

        model = Model()
        input_example = {
            "input1": np.random.rand(1, 3, 224, 224).astype(np.float32),
            "input2": np.random.rand(1, 3, 224, 224).astype(np.float32),
        }
        signature = infer_signature(input_example, model.predict(None, input_example))
        with mlflow.start_run() as run:
            mlflow.pyfunc.log_model("pyfunc-model", python_model=model, input_example=input_example, signature=signature)
        return run, "pyfunc-model"


class HFTokenizerModel(TestModel):
    model_name = "mlflow_hf_tokenizer"
    input_examples = [
        {"text_input": np.array([[b"my string0"], [b"my string1"]], dtype=object)},
    ]
    skip_output_check = True

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def load_context(self, context):
                from joblib import load

                self.tokenizer = load(context.artifacts["tokenizer"])

            def predict(self, context, model_input: dict[str, np.array], params=None) -> dict:
                model_input = model_input["text_input"]
                inputs = model_input.squeeze().tolist()
                tokens = self.tokenizer(
                    inputs, return_tensors="np", padding="max_length", truncation=True, max_length=16
                )
                return dict(tokens)

        tmp_path = tempfile.mkdtemp()
        with mlflow.start_run() as run:
            from joblib import dump

            tokenizer_path = f"{tmp_path}/tokenizer.joblib"
            tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
            dump(tokenizer, tokenizer_path)

            model = Model()
            input_example = {"text_input": np.array([["hello world"]], dtype=object)}
            input_schema = Schema([TensorSpec(np.dtype(object), (-1, 1), name="text_input")])
            output_schema = Schema(
                [
                    TensorSpec(np.dtype(np.int64), (-1, -1), name="attention_mask"),
                    TensorSpec(np.dtype(np.int64), (-1, -1), name="input_ids"),
                    TensorSpec(np.dtype(np.int64), (-1, -1), name="token_type_ids"),
                ]
            )
            signature = ModelSignature(input_schema, output_schema)
            mlflow.pyfunc.log_model(
                python_model=model,
                artifact_path="hf-tokenizer",
                input_example=input_example,
                signature=signature,
                artifacts={"tokenizer": tokenizer_path},
            )
        return run, "hf-tokenizer"


class TransformerModel(TestModel):
    model_name = "mlflow_transformer_model"
    input_examples = [
        {"input0": np.array([b"Mary had a little lamb.", b"I'm a little teapot; short and stout."], dtype=object)},
    ]
    output_examples = [
        {
            "output0": np.array(
                [
                    '[{"entity": "B-PER", "score": 0.8710882067680359, "index": 1, "word": "Mary", "start": 0, "end": 4}]',
                    "[]",
                ],
                dtype=object,
            )
        }
    ]

    @staticmethod
    def array_approx_equal(x: np.array, y: np.array):
        for r1, r2 in zip(x, y):
            r1, r2 = json.loads(r1), json.loads(r2)
            if len(r1) != len(r2):
                return False
            for i in range(len(r1)):
                if r1[i].keys() != r2[i].keys():
                    return False
                for k in r1[i].keys():
                    if isinstance(r1[i][k], str):
                        if r1[i][k] != r2[i][k]:
                            return False
                    else:
                        if not np.isclose(r1[i][k], r2[i][k]):
                            return False
        return True

    @classmethod
    def create_model(cls):
        input_example = [
            "Mary had a little lamb.",
        ]
        tokenizer = AutoTokenizer.from_pretrained("dslim/distilbert-NER")
        model = AutoModelForTokenClassification.from_pretrained("dslim/distilbert-NER")
        ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer)
        signature = infer_signature(input_example, ner_pipeline(input_example))
        with mlflow.start_run() as run:
            mlflow.transformers.log_model(
                transformers_model=ner_pipeline,
                artifact_path="transformer-model",
                input_example=input_example,
                signature=signature,
                example_no_conversion=True,
                # this is necessary to avoid conversion of the input example to a tf-serving format ndarray which is not supported by the model
            )
        return run, "transformer-model"


class SentenceTransformerModel(TestModel):
    model_name = "mlflow_sentence_transformer_model"
    input_examples = [
        {"input0": np.array([b"my string0", b"my string1"], dtype=object)},
    ]
    skip_output_check = True

    @classmethod
    def create_model(cls):
        input_example = [
            "Mary had a little lamb.",
        ]
        model_pipeline = SentenceTransformer("BAAI/bge-small-en-v1.5")
        signature = infer_signature(input_example, model_pipeline.encode(input_example))
        with mlflow.start_run() as run:
            mlflow.sentence_transformers.log_model(
                model=model_pipeline,
                artifact_path="transformer-model",
                input_example=input_example,
                signature=signature,
            )
        return run, "transformer-model"


class ColSpecModel(TestModel):
    model_name = "mlflow_colspec_model"
    input_examples = [
        {"input": np.array([b"one", b"three"], dtype=object), "topk": np.array([10, 10], dtype=np.int32)},
        {"input": np.array([b"two", b"four"], dtype=object), "topk": np.array([9, 10], dtype=np.int32)},
    ]
    output_examples = [
        {
            "predict_cats": np.array(["one", "three"], dtype=object),
            "predict_probs": np.array([10, 10], dtype=np.float32),
        },
        {"predict_cats": np.array(["two", "four"], dtype=object), "predict_probs": np.array([9, 9], dtype=np.float32)},
    ]

    @classmethod
    def create_model(cls):
        class MyModel(mlflow.pyfunc.PythonModel):
            def predict(self, context, input_data):
                topk = input_data["topk"].tolist()[0]
                return {"predict_cats": input_data["input"], "predict_probs": np.array([topk] * len(input_data))}

        model = MyModel()
        input_example = pd.DataFrame({"input": ["3m tape", "glove"], "topk": np.int32(10)})
        input_schema = Schema([ColSpec("string", "input"), ColSpec("integer", "topk", required=True)])
        output_schema = Schema([ColSpec("string", "predict_cats"), ColSpec("float", "predict_probs")])
        signature = ModelSignature(inputs=input_schema, outputs=output_schema)

        with mlflow.start_run() as run:
            mlflow.pyfunc.log_model("pyfunc-model", python_model=model, input_example=input_example, signature=signature)
        return run, "pyfunc-model"


ALL_MODELS = sorted(
    [
        obj
        for name, obj in globals().items()
        if isinstance(obj, type) and issubclass(obj, TestModel) and obj != TestModel
    ],
    key=lambda x: x.model_name,
)

PY12_TRITON_MODELS = ALL_MODELS[::2]
PY13_TRITON_MODELS = set(ALL_MODELS) - set(PY12_TRITON_MODELS)

TRITON_MODELS = PY13_TRITON_MODELS if PYTHON_VERSION == "3.13" else PY12_TRITON_MODELS
