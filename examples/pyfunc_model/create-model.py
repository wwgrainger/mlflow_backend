import mlflow
import mlflow.pyfunc
import numpy as np
import torch
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, TensorSpec


class PytorchModel(torch.nn.Module):
    def forward(self, x):
        return x * 2


class MyModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Load a PyTorch model
        self.pytorch_model = PytorchModel()
        # In a real scenario, you would load model weights here

    def predict(self, context, model_input):
        return self.pytorch_model(model_input["input"])


if __name__ == "__main__":
    # Create model
    mlflow.set_tracking_uri("./mlruns")
    mlflow.set_experiment("example_pyfunc_model")

    # Define model signature
    # It is highly recommened to specify your model signature with TensorSpec for pyfunc models to ensure compatibility with Triton
    signature = ModelSignature(
        Schema([TensorSpec(np.dtype(np.float32), (-1, -1), name="input")]),
        Schema([TensorSpec(np.dtype(np.float32), (-1, -1), name="output")]),
    )

    with mlflow.start_run():
        model = MyModel()
        mlflow.pyfunc.log_model(
            artifact_path="my_pyfunc_model",
            python_model=model,
            signature=signature,
            registered_model_name="example-pyfunc-model",
        )
