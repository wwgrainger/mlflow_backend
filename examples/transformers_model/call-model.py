import json

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import np_to_triton_dtype

triton_client = httpclient.InferenceServerClient(url="localhost:8000", ssl=False)

input0 = np.array(["Mary had a little lamb whose fleece was white as snow."], dtype=np.object_)
inputs = [httpclient.InferInput("input0", list(input0.shape), np_to_triton_dtype(input0.dtype))]

inputs[0].set_data_from_numpy(input0)
response = triton_client.infer("transformers-model", inputs)

print("input:\n", input0)

# all transformers models return json encoded strings as output
print("model response:\n", json.loads(response.as_numpy("output0")[0].decode("utf-8")))
