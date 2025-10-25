import subprocess
from unittest.mock import patch

import pytest

from mlflow_backend_utils.conda_pack_utils import can_build_conda_pack_local


@pytest.mark.parametrize(
    "which_value, system_value, machine_value, expected_result, expected_message",
    [
        ("/usr/bin/conda", "Linux", "x86_64", True, "Local platform matches requested platform."),
        ("/usr/bin/conda", "Linux", "arm64", False, "Local platform arm64 does not match requested platform x86."),
        (
            None,
            "Linux",
            "x86_64",
            False,
            "Conda command not found. Please install conda to build conda pack in local environment.",
        ),
        ("/usr/bin/conda", "Windows", "x86_64", False, "Conda pack can only be built on Linux operating systems."),
    ],
)
@patch("mlflow_backend_utils.conda_pack_utils.shutil.which")
@patch("mlflow_backend_utils.conda_pack_utils._platform.system")
@patch("mlflow_backend_utils.conda_pack_utils._platform.machine")
def test_can_build_conda_pack_local(
    mock_machine, mock_system, mock_which, which_value, system_value, machine_value, expected_result, expected_message
):
    mock_which.return_value = which_value
    mock_system.return_value = system_value
    mock_machine.return_value = machine_value
    result, message = can_build_conda_pack_local("x86")
    assert result is expected_result
    assert message == expected_message


def test_can_build_conda_pack_local_fail():
    with pytest.raises(ValueError, match="Unknown platform: unknown_platform"):
        can_build_conda_pack_local("unknown_platform")
