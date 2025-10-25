import mlflow
from mlflow.models import infer_signature
from sentence_transformers import SentenceTransformer

if __name__ == "__main__":
    # Create model
    mlflow.set_tracking_uri("./mlruns")
    mlflow.set_experiment("example-sentence-transformer-model")

    input_example = ["my example sentence"]
    model_pipeline = SentenceTransformer("BAAI/bge-small-en-v1.5")
    signature = infer_signature(input_example, model_pipeline.encode(input_example))
    with mlflow.start_run() as run:
        mlflow.sentence_transformers.log_model(
            model=model_pipeline,
            artifact_path="transformer-model",
            input_example=input_example,
            signature=signature,
            registered_model_name="example-st-model",
        )
