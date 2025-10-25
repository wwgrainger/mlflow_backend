import mlflow
from mlflow.models import infer_signature
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

if __name__ == "__main__":
    # Create model
    mlflow.set_tracking_uri("./mlruns")
    mlflow.set_experiment("example-sentence-transformer-model")

    input_example = [
        "Mary had a little lamb whose fleece was white as snow.",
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
            registered_model_name="example-transformers-model",
        )
