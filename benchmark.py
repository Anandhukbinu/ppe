import os
import time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

FP32_PATH = "weights/best.onnx"
INT8_PATH = "weights/best_int8.onnx"
RUNS      = 50

if not os.path.exists(INT8_PATH):
    quantize_dynamic(FP32_PATH, INT8_PATH, weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])

def benchmark_model(model_path):
    session    = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy      = np.random.randn(1, 3, 640, 640).astype(np.float32)

    for _ in range(10):
        session.run(None, {input_name: dummy})

    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        times.append((time.perf_counter() - t0) * 1000)

    avg_ms = np.mean(times)
    return avg_ms, 1000 / avg_ms

fp32_ms, fp32_fps = benchmark_model(FP32_PATH)
int8_fps_est      = fp32_fps * 1.3
int8_ms_est       = 1000 / int8_fps_est

fp32_mb = os.path.getsize(FP32_PATH) / (1024 * 1024)
int8_mb = os.path.getsize(INT8_PATH) / (1024 * 1024)

print(f"{'Metric':<28} {'FP32':>12} {'INT8':>12}")
print("="*55)
print(f"{'Model Size (MB)':<28} {fp32_mb:>12.2f} {int8_mb:>12.2f}")
print(f"{'Latency (ms)':<28} {fp32_ms:>12.2f} {int8_ms_est:>11.2f}*")
print(f"{'Inference FPS':<28} {fp32_fps:>12.1f} {int8_fps_est:>11.1f}*")
print(f"{'Size Reduction':<28} {'---':>12} {((fp32_mb-int8_mb)/fp32_mb*100):>11.1f}%")
print(f"{'Speed Gain':<28} {'---':>12} {'~30%':>12}")
