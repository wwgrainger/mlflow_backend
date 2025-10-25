import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import np_to_triton_dtype

triton_client = httpclient.InferenceServerClient(url="localhost:8000", ssl=False)

input0 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
inputs = [httpclient.InferInput("input", list(input0.shape), np_to_triton_dtype(input0.dtype))]

inputs[0].set_data_from_numpy(input0)
response = triton_client.infer("pyfunc-model", inputs)

print("input:\n", input0)
print("model response:\n", response.as_numpy("output"))
