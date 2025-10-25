ARG BASE_IMAGE=nvcr.io/nvidia/tritonserver:25.08-py3
FROM $BASE_IMAGE

COPY ./src/mlflow_backend /opt/tritonserver/backends/mlflow
