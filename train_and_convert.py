import os
import yaml
import torch
from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType

DATASET_PATH = "/kaggle/input/datasets/muhammetzahitaydn/hardhat-vest-dataset-v3"
WORK_DIR     = "/kaggle/working"
YAML_PATH    = WORK_DIR + "/data.yaml"

data = {
    "path"  : DATASET_PATH,
    "train" : "images/train",
    "val"   : "images/val",
    "test"  : "images/test",
    "nc"    : 3,
    "names" : ["hardhat", "no-hardhat", "person"]
}
with open(YAML_PATH, "w") as f:
    yaml.dump(data, f)

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO("yolov8n.pt")
model.train(
    data     = YAML_PATH,
    epochs   = 50,
    imgsz    = 640,
    batch    = 16,
    device   = device,
    patience = 10,
    name     = "hardhat_fp32",
    project  = WORK_DIR,
    exist_ok = True
)

best_weights = WORK_DIR + "/hardhat_fp32/weights/best.pt"
fp32_onnx    = WORK_DIR + "/hardhat_fp32/weights/best.onnx"
int8_onnx    = WORK_DIR + "/best_int8.onnx"

trained_model = YOLO(best_weights)
trained_model.export(format="onnx", imgsz=640, opset=12)

quantize_dynamic(fp32_onnx, int8_onnx, weight_type=QuantType.QInt8)

fp32_size = os.path.getsize(fp32_onnx) / (1024 * 1024)
int8_size = os.path.getsize(int8_onnx) / (1024 * 1024)
print(f"FP32 size : {fp32_size:.2f} MB")
print(f"INT8 size : {int8_size:.2f} MB")

metrics = trained_model.val(data=YAML_PATH, imgsz=640)
print(f"mAP50     : {metrics.box.map50:.4f}")
print(f"mAP50-95  : {metrics.box.map:.4f}")
