import cv2
import time
import collections
import numpy as np
import onnxruntime as ort

MODEL_PATH  = "weights/best.onnx"
IMG_SIZE    = 640
CONF_THRESH = 0.35
IOU_THRESH  = 0.45
CLASS_NAMES = ["hardhat", "no-hardhat", "person"]
COLORS      = [(57, 255, 20), (0, 50, 255), (255, 165, 0)]

def preprocess(frame):
    h, w   = frame.shape[:2]
    scale  = IMG_SIZE / max(h, w)
    new_w  = int(w * scale)
    new_h  = int(h * scale)
    pad_x  = (IMG_SIZE - new_w) // 2
    pad_y  = (IMG_SIZE - new_h) // 2
    canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = cv2.resize(frame, (new_w, new_h))
    tensor = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis]
    return tensor, scale, pad_x, pad_y

def postprocess(output, orig_shape, scale, pad_x, pad_y):
    h, w  = orig_shape[:2]
    pred  = output[0][0].T
    cids  = np.argmax(pred[:, 4:], axis=1)
    confs = pred[np.arange(len(pred)), 4 + cids]
    mask  = confs >= CONF_THRESH
    pred, cids, confs = pred[mask], cids[mask], confs[mask]

    if len(pred) == 0:
        return []

    cx, cy, bw, bh = pred[:,0], pred[:,1], pred[:,2], pred[:,3]
    boxes = np.stack([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2], axis=1)
    boxes[:, [0,2]] = (boxes[:, [0,2]] - pad_x) / scale
    boxes[:, [1,3]] = (boxes[:, [1,3]] - pad_y) / scale
    boxes = np.clip(boxes, 0, [w, h, w, h])

    boxes_xywh = boxes.copy()
    boxes_xywh[:, 2] -= boxes_xywh[:, 0]
    boxes_xywh[:, 3] -= boxes_xywh[:, 1]
    indices = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), confs.tolist(), CONF_THRESH, IOU_THRESH)

    results = []
    for i in (indices.flatten() if len(indices) > 0 else []):
        x1, y1, x2, y2 = boxes[i].astype(int)
        results.append((x1, y1, x2, y2, float(confs[i]), int(cids[i])))
    return results

def draw(frame, detections, fps, pre_ms, post_ms):
    for x1, y1, x2, y2, conf, cid in detections:
        color = COLORS[cid]
        label = CLASS_NAMES[cid] + " " + str(round(conf, 2))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - lh - 6), (x1 + lw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1+2, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 1)

    cv2.rectangle(frame, (5, 5), (280, 110), (0, 0, 0), -1)
    cv2.putText(frame, f"Inference FPS : {fps:.1f}",     (10, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 1)
    cv2.putText(frame, f"Pre-proc (ms) : {pre_ms:.2f}",  (10, 55),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 1)
    cv2.putText(frame, f"Post/NMS (ms) : {post_ms:.2f}", (10, 80),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 1)
    cv2.putText(frame, f"Detections    : {len(detections)}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,255), 1)

session    = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
cap        = cv2.VideoCapture("test1.mp4")
fps_queue  = collections.deque(maxlen=30)

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    t0 = time.perf_counter()
    tensor, scale, pad_x, pad_y = preprocess(frame)
    pre_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    output = session.run(None, {input_name: tensor})
    infer_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    detections = postprocess(output, frame.shape, scale, pad_x, pad_y)
    post_ms = (time.perf_counter() - t2) * 1000

    fps_queue.append(1000 / infer_ms)
    live_fps = float(np.mean(fps_queue))

    draw(frame, detections, live_fps, pre_ms, post_ms)

    cv2.imshow("Hardhat PPE Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()