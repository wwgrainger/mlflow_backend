# End-to-End Testing Suite

The e2e test suite validates that MLflow models with various flavors and signatures load correctly into the `mlflow_backend` and produce expected outputs. Unlike unit or integration tests, these tests exercise the full pipeline from MLflow model creation through Triton serving, ensuring compatibility across different MLflow versions, Python environments, and Triton server configurations.

## How This Module Is Organized

The e2e suite consists of four main components:

### 1. Model Catalog (`model_catalog.py`)
Defines the test models that exercise different MLflow flavors, input/output schemas, and edge cases. Each model inherits from the `TestModel` base class and implements:

- **Model definition**: A `create_model()` class method that logs a model to MLflow with appropriate signatures and artifacts.
- **Test cases**: `input_examples` and `output_examples` that validate inference behavior.
- **Model metadata**: A unique `model_name` and optional flags like `skip_output_check` for models where exact outputs vary (e.g., neural network predictions).

The catalog exports `ALL_MODELS` (every test model) and `TRITON_MODELS` (a subset split across Python versions to parallelize CI testing).

### 2. Triton Model Repository Builder (`build_triton_model_repo.py`)
A standalone script that constructs the Triton model repository from the catalog. For each model in `TRITON_MODELS`, it:

1. Retrieves or creates the MLflow model via `get_or_create_mlflow_model()`.
2. Downloads model artifacts to a local directory.
3. Builds a [conda-pack](https://github.com/triton-inference-server/python_backend?tab=readme-ov-file#creating-custom-execution-environments) environment for the model based on its `requirements.txt`.
4. Generates a `config.pbtxt` with the correct input/output specifications.
5. Copies the [Triton Python backend stub](https://github.com/triton-inference-server/python_backend?tab=readme-ov-file#building-custom-python-backend-stub) (if needed for non-default Python versions).

This script is invoked as part of the CI pipeline to prepare the test environment before running Triton server tests.

### 3. Python Environment Tests (`test_models_python.py`)
Validates models using the `TritonPythonModel` class directly (without a running Triton server). Each test:

- Downloads the model artifacts.
- Constructs a model config from the MLflow signature.
- Initializes the backend and runs inference with the model's `input_examples`.
- Verifies outputs match `output_examples` (unless `skip_output_check` is set).

Run these with:
```bash
nox -s "e2e_python_tests(mlflow='2.22.1')"
```

These tests are parameterized by MLflow version to ensure compatibility across the versions specified in `noxfile.py`.

### 4. Triton Server Tests (`test_models_triton.py`)
Validates models against a live Triton server instance. Each test:

- Connects to Triton via the HTTP client (`localhost:8000`).
- Sends inference requests for each `input_example` using the Triton client API.
- Verifies outputs match expected results.

Run these with:
```bash
nox -s "e2e_triton_tests(python_version='3.13')"
```

These tests are parameterized by Python version to test models in both Python 3.12 and 3.13 environments, as defined in `TRITON_MODELS`.

## Adding a New Test Model

To add coverage for a new MLflow flavor, input schema, or edge case, follow these steps:

### Step 1: Define Your Test Model Class
Add a new class to `model_catalog.py` that inherits from `TestModel`. For example:

```python
class MyNewModel(TestModel):
    model_name = "mlflow_my_new_model"
    input_examples = [
        {"feature": np.array([1.0, 2.0], dtype=np.float32)},
    ]
    output_examples = [
        {"prediction": np.array([3.0], dtype=np.float32)},
    ]

    @classmethod
    def create_model(cls):
        class Model(mlflow.pyfunc.PythonModel):
            def predict(self, context, model_input, params=None):
                return model_input["feature"].sum()

        model = Model()
        input_example = pd.DataFrame({"feature": [1.0, 2.0]})
        signature = infer_signature(input_example, model.predict(None, input_example))

        with mlflow.start_run() as run:
            mlflow.pyfunc.log_model(
                "pyfunc-model",
                python_model=model,
                signature=signature
            )
        return run, "pyfunc-model"
```

**Key requirements**:
- `model_name` must be unique across all models in the catalog.
- `input_examples` and `output_examples` must use numpy arrays (Triton's native format) with explicit dtypes. String inputs should use `dtype=object` with byte strings (e.g., `b"text"`).
- `create_model()` must return the MLflow run and artifact path.
- Use `skip_output_check = True` if exact outputs cannot be validated (e.g., models with randomness or large numerical variance).

### Step 2: Add Test Data
Provide at least one `input_example` and corresponding `output_example`. The e2e tests iterate over these pairs to validate inference behavior.

For models where outputs vary (like neural networks), set `skip_output_check = True` and the tests will only verify that inference completes without error.

### Step 3: Test Locally
Before committing, verify your model works in both test modes:

```bash
# Test with Python environment (faster, no Triton server required)
nox -s "e2e_python_tests(mlflow='2.22.1')"

# Alternatively you can run the python e2e tests directly with pytest
pytest tests/e2e/test_models_python.py

# Test with Triton server (in original terminal)
nox -s "e2e_triton_tests(python_version='3.12')"
```

### Step 4: Update Model Distribution (Optional)
If you want your model included in CI across all Python versions, it will automatically be added via the `ALL_MODELS` list. The `TRITON_MODELS` variable splits models between Python 3.12 and 3.13 environments to parallelize testing. No changes are needed unless you want to control which Python version tests your model.

## Testing Notes

- **MLflow tracking URI**: Models are logged to `mlruns/<python_version>/<mlflow_version>` to isolate runs across environments.
- **Model registration**: `get_or_create_mlflow_model()` checks if a model version exists before creating it, so re-running tests won't duplicate models.
- **Triton repository structure**: The repository builder creates a layout like:
  ```
  triton-repo/
    model_name/
      config.pbtxt
      conda-pack.tar.gz
      triton_python_backend_stub  # if non-default Python version
      1/
        MLmodel
        python_env.yaml
        requirements.txt
        model artifacts...
  ```
- **Conda channel configuration**: Set `CONDA_CHANNEL` environment variable to use a custom conda channel (defaults to `conda-forge`).

## Common Issues

### Model Fails to Load in Triton
- Verify the `config.pbtxt` matches your model's input/output signature (check names, dtypes, and shapes).
- Ensure all your required dependencies are specified in your model's `requirements.txt` file.
- Check Triton logs for detailed error messages (`docker logs <container_id>`).

### Output Mismatch in Tests
- String outputs: Triton returns byte strings for `TYPE_STRING` tensors, so your `output_examples` should use `dtype=object` with regular strings. The test framework handles encoding.
- Leverage `skip_output_check=True` for models with non-deterministic outputs or low testing value on exact matches (e.g., deep learning models).

### MLflow Version Incompatibilities
If your model requires features from a specific MLflow version, update the list of tested MLFlow versions in `noxfile.py` and run tests against all supported versions to ensure backward compatibility.

## Need Help?

If you run into issues adding a new model, check existing models in `model_catalog.py` for patterns that match your use case:
- **String inputs/outputs**: `ToUpperModel`, `CombineModel`
- **Multi-dimensional tensors**: `MultiDimInputsModel`, `EffnetModel`
- **Multiple outputs**: `AddSubModel`, `ONNXAddSubModel`
- **Hugging Face models**: `TransformerModel`, `SentenceTransformerModel`
- **ColSpec schemas**: `ColSpecModel`

You can also open an issue describing the MLflow flavor or schema you're trying to test, and we'll help guide you through the implementation.
