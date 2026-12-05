import time
import numpy as np
import onnxruntime as ort

MODEL_PATH = "models/yolov8n.onnx"

#! SessionOptions let us tune how the runtime uses our CPU
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2               #*your CPU has 2 cores, so we can use 2 threads
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL  #*optimize the model for faster inference

session = ort.InferenceSession(
    MODEL_PATH, sess_options = opts, providers = ["CPUExecutionProvider"]
)

inp = session.get_inputs()[0]
out = session.get_outputs()[0]
print("Input :", inp.name, inp.shape, inp.type)
print("Output :", out.name, out.shape, out.type)

#* Fake image: all zeros, shape(batch, channels, height, width)
dummy = np.zeros((1,3,320,320), dtype=np.float32)

#Warmup: the first run is slower(memory setup), so don't count it in your benchmarks
session.run(None, {inp.name: dummy})

runs = 30
start = time.time()
for _ in range(runs):
    result = session.run(None, {inp.name: dummy})
elapsed = time.time() - start
print("Output array shape:", result[0].shape)
print(f"Average inference time: {elapsed/runs*1000:.1f} ms -> {runs/elapsed:.1f} FPS(model only)")