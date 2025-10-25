# MLFlow Sentence Transformers Model Example

This example demonstrates the usage of the mlflow_backend to serve a MLFlow Sentence Transformers model using NVIDIA Triton Inference Server.
This guide assumes you have a python environment setup and Docker installed on your machine.

1. **Install Requirements**: Ensure you have the necessary dependencies installed. You can install them using pip.

```copy
pip install -r requirements.txt
```

2. **Create Model**: Use the provided `create-model.py` script to create and save a simple MLFlow PyFunc model.

```copy
python create-model.py
```

3. **Download Model**: This will create a directory named `mlflow_model` containing the saved model.

```copy
mlflow artifacts download -u models:/example-transformers-model/1 -d ./model-repo/transformers-model/1
```

4. **Build Python Backend Stub**: Use the `mlflow-backend-utils` CLI to build the Python backend stub for Triton.

```copy
mlflow-backend-utils build-stub \
  --python-version $(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')") \
  --triton-version r25.08 \
  --output-path ./model-repo/transformers-model/triton_python_backend_stub
```

5. **Create Conda Execution Environment**: Create a conda-pack execution environment for the model.

```copy
mlflow-backend-utils build-env \
  --python-version $(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')") \
  --requirements ./model-repo/transformers-model/1/requirements.txt \
  --output-path ./model-repo/transformers-model/conda-pack.tar.gz
```

6. **Generate Triton Model Configuration**: Generate the Triton model configuration file.

```copy
mlflow-backend-utils build-config \
  --model-path ./model-repo/transformers-model/1 \
  --conda-pack-path ./model-repo/transformers-model/conda-pack.tar.gz \
  --default-max-batch-size 1024 > ./model-repo/transformers-model/config.pbtxt
```

7. **Start Triton Server**: Finally, start the Triton Inference Server with the model repository.

```copy
backend_path=$(python -c "import mlflow_backend; from pathlib import Path; print(Path(mlflow_backend.__file__).parent.absolute())")
docker run --rm -p8000:8000 -p8001:8001 -p8002:8002 \
  -v ./model-repo:/models \
  -v ${backend_path}:/opt/tritonserver/backends/mlflow \
  nvcr.io/nvidia/tritonserver:25.08-py3 \
  tritonserver --model-repository=/models
```

8. **Test the Model**: You can now send inference requests to the Triton server to test the deployed MLFlow PyFunc model.

```copy
python call-model.py
```
