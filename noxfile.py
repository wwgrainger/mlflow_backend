import time

import nox
import requests


@nox.session(reuse_venv=True, python="3.12")
def unit_tests(session: nox.Session):
    session.run("poetry", "install", "--with", "dev", external=True)
    session.run("pytest", "-s", "tests/unit", env={"PYTHONPATH": "src"}, external=True)


@nox.session(reuse_venv=True, python="3.12")
def integration_tests(session: nox.Session):
    session.run("poetry", "install", "--with", "dev", external=True)
    session.run("pytest", "-s", "tests/integration", env={"PYTHONPATH": "src"}, external=True)


@nox.session(reuse_venv=True, python="3.12")
@nox.parametrize(
    "mlflow",
    ["2.12.2", "2.13.2", "2.14.3", "2.15.1", "2.16.2", "2.17.2", "2.18.0", "2.19.0", "2.20.4", "2.21.3", "2.22.1"],
)
def e2e_python_tests(session: nox.Session, mlflow):
    session.run("poetry", "install", "--with", "dev", external=True)
    session.install(f"mlflow=={mlflow}")
    session.run(
        "pytest", "-s", "tests/e2e/test_models_python.py", env={"PYTHONPATH": "src:src/mlflow_backend"}, external=True
    )


@nox.session(reuse_venv=True, python=["3.12", "3.13"])
def e2e_triton_tests(session: nox.Session):
    session.run("poetry", "install", "--with", "dev", external=True)
    session.run("python", "tests/e2e/build_triton_model_repo.py", env={"PYTHONPATH": "."})
    session.run("docker", "compose", "down", external=True)
    session.run("docker", "compose", "up", "--build", "-d", external=True)

    i = 0
    ready = False
    while i < 40 and not ready:
        try:
            response = requests.get("http://localhost:8000/v2/health/ready")
            if response.status_code == 200:
                ready = True
        except requests.exceptions.RequestException:
            pass
        i += 1
        time.sleep(15)

    if not ready:
        raise Exception("Triton server is not ready after 40 attempts.")

    session.run("pytest", "-s", "tests/e2e/test_models_triton.py", env={"PYTHONPATH": "."})
    session.run("docker", "compose", "down", external=True)
