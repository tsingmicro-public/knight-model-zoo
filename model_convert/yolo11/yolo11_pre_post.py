"""
yolo11 前后处理 (对齐 ultralytics predictor / Detect._inference + non_max_suppression)

模型输出(6个, 见 yolo11_config.json output-name, 取 Detect 头每个尺度最后一层 Conv):
    462 / 487 / 512 (cv2.{i}.2/Conv 输出)        [1, 64, H, W]  box DFL 分布 (4 x reg_max 16)
    /model.23/cv3.{i}/cv3.{i}.2/Conv_output_0  [1, 80, H, W]  class logits (sigmoid 在后处理中做)
    i = 0/1/2 对应 stride 8/16/32, H = W = 80/40/20, 共 8400 个 anchor
    (onnx 原始输出中的 ReduceSum/Clip 分支为 score_sum, 检测不需要, 不取)

预处理: LetterBox(640, center, pad=114) -> BGR2RGB -> HWC2CHW
后处理: DFL(softmax 期望) -> dist2bbox((grid+0.5) * stride) -> sigmoid -> conf 过滤 -> NMS -> 映射回原图 -> 画框
"""
import os
import csv
import argparse

import cv2
import numpy as np
import torch
import torchvision

MODEL_H, MODEL_W = 640, 640
NC = 80
REG_MAX = 16
STRIDES = (8, 16, 32)
NUM_ANCHORS = sum((MODEL_H // s) * (MODEL_W // s) for s in STRIDES)    # 8400

BOX_OUTPUTS = ['462', '487', '512']    # /model.23/cv2.{i}/cv2.{i}.2/Conv 的输出 (onnx 中直接作为图输出命名)
CLS_OUTPUTS = [f'/model.23/cv3.{i}/cv3.{i}.2/Conv_output_0' for i in range(len(STRIDES))]
ONNX_OUTPUTS = BOX_OUTPUTS + CLS_OUTPUTS
BOX_SHAPES = [[1, 4 * REG_MAX, MODEL_H // s, MODEL_W // s] for s in STRIDES]
CLS_SHAPES = [[1, NC, MODEL_H // s, MODEL_W // s] for s in STRIDES]


def sim_result_name(output_name):
    """仿真输出文件名 (Knight 将 output-name 中的 '/' 替换为 '_')"""
    return 'result-' + output_name.replace('/', '_') + '_p.txt'


DEBUG = 1                   # 1-打印分数统计及阈值附近被滤掉的候选框
DEBUG_LOW_CONF = 0.1        # DEBUG 时打印 (DEBUG_LOW_CONF, conf_thres] 的候选框
conf_thres = 0.25           # ultralytics predictor 默认 0.25
iou_thres = 0.7             # ultralytics predictor 默认 0.7
max_det = 300
max_nms = 30000
max_wh = 7680

NAMES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
         'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
         'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
         'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
         'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
         'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
         'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
         'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
         'teddy bear', 'hair drier', 'toothbrush']

COLOR = [(56, 243, 185), (115, 75, 60), (144, 104, 184), (169, 44, 185), (120, 114, 14), (175, 148, 64),
         (185, 128, 123), (128, 20, 242), (46, 142, 155), (235, 190, 146), (159, 153, 22), (200, 147, 12),
         (62, 204, 55), (195, 222, 102), (102, 157, 69), (190, 150, 129), (5, 196, 168), (45, 252, 198),
         (189, 188, 31), (75, 94, 195), (240, 207, 111), (216, 47, 134), (75, 213, 43), (130, 73, 139),
         (14, 151, 212), (81, 138, 111), (76, 119, 95), (98, 68, 64), (39, 172, 252), (4, 93, 90)]


########################## preprocess ##########################################
def letterbox(im, new_shape=(MODEL_H, MODEL_W), color=(114, 114, 114)):
    """对齐 ultralytics.data.augment.LetterBox (auto=False, center=True, INTER_LINEAR)"""
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = max(round(w * r), 1), max(round(h * r), 1)
    dw, dh = (new_shape[1] - new_unpad[0]) / 2, (new_shape[0] - new_unpad[1]) / 2
    if (w, h) != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def preprocess(img_path, input_dtype='float', save_path=None):
    """返回 [1,3,640,640] 输入; float 为 0~1, uint8 为 0~255 (量化模型输入, 归一化在模型内)"""
    img = cv2.imread(img_path)                          # BGR HWC
    assert img is not None, f'Image Not Found {img_path}'
    img = letterbox(img)
    data = np.ascontiguousarray(img.transpose((2, 0, 1))[::-1])[None]   # HWC->CHW, BGR->RGB
    if input_dtype == 'float':
        data = data.astype(np.float32) / 255.0
    if save_path:
        data.tofile(os.path.join(save_path, 'model_input.bin'))
        print(f'[Info]save model input {save_path}/model_input.bin, shape:{data.shape}, dtype:{data.dtype}')
    return data


########################## model outputs ##########################################
def txt2tensor(result_file, shape):
    """读取 Knight 仿真结果 txt -> float tensor(shape)"""
    values = []
    with open(result_file) as f:
        for row in csv.reader(f):
            if not row or '[' in row[0] or 'SHAPE' in row[0] or '#LAYER_NAME' in row[0]:
                continue
            values.extend(float(x) for x in row if x.strip())
    t = torch.tensor(values, dtype=torch.float32)
    assert t.numel() == int(np.prod(shape)), f'{result_file} numel {t.numel()} != {shape}'
    return t.reshape(shape)


def load_sim_outputs(result_dir):
    boxes = [txt2tensor(os.path.join(result_dir, sim_result_name(n)), s) for n, s in zip(BOX_OUTPUTS, BOX_SHAPES)]
    clses = [txt2tensor(os.path.join(result_dir, sim_result_name(n)), s) for n, s in zip(CLS_OUTPUTS, CLS_SHAPES)]
    return boxes, clses


def run_onnx(onnx_path, img_path):
    """float onnx 对照: 将 6 个 Detect 头 Conv 中间节点设为输出"""
    import onnx
    import onnxruntime as ort
    model = onnx.load(onnx_path)
    exist = {o.name for o in model.graph.output}
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(n) for n in ONNX_OUTPUTS if n not in exist)
    sess = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    outs = sess.run(ONNX_OUTPUTS, {sess.get_inputs()[0].name: preprocess(img_path, 'float')})
    outs = [torch.from_numpy(o).float() for o in outs]
    return outs[:len(STRIDES)], outs[len(STRIDES):]


########################## postprocess ##########################################
def make_anchors():
    """对齐 ultralytics.utils.tal.make_anchors (grid_cell_offset=0.5) -> points [8400,2], strides [8400,1]"""
    points, strides = [], []
    for s in STRIDES:
        h, w = MODEL_H // s, MODEL_W // s
        sy, sx = torch.meshgrid(torch.arange(h, dtype=torch.float32) + 0.5,
                                torch.arange(w, dtype=torch.float32) + 0.5, indexing='ij')
        points.append(torch.stack((sx, sy), -1).view(-1, 2))
        strides.append(torch.full((h * w, 1), float(s)))
    return torch.cat(points), torch.cat(strides)


def dfl(box):
    """DFL: [1, 64, N] -> [1, 4, N], 每条边 16 个 bin 做 softmax 后求期望"""
    b, _, n = box.shape
    prob = box.view(b, 4, REG_MAX, n).softmax(2)
    proj = torch.arange(REG_MAX, dtype=torch.float32).view(1, 1, REG_MAX, 1)
    return (prob * proj).sum(2)


def decode(box_list, cls_list):
    """-> boxes [8400,4] xyxy (640 坐标), scores [8400,80]"""
    box = torch.cat([b.reshape(1, 4 * REG_MAX, -1) for b in box_list], 2)     # [1, 64, 8400]
    cls = torch.cat([c.reshape(1, NC, -1) for c in cls_list], 2)              # [1, 80, 8400]
    anchors, strides = make_anchors()
    lt, rb = dfl(box)[0].T.split(2, 1)                                        # [8400, 2] x2
    boxes = torch.cat((anchors - lt, anchors + rb), 1) * strides
    scores = cls[0].T.sigmoid()
    return boxes, scores


def postprocess(box_list, cls_list):
    """对齐 ultralytics non_max_suppression (multi_label=False, agnostic=False)
    -> (n,6) [x1, y1, x2, y2, conf, cls], 640 坐标"""
    boxes, scores = decode(box_list, cls_list)
    conf, label = scores.max(1)
    if DEBUG:
        print(f'[Debug]box min:{boxes.min():.2f} max:{boxes.max():.2f}, '
              f'score max:{conf.max():.4f}, num > conf_thres:{(conf > conf_thres).sum().item()}')
        near = (conf > DEBUG_LOW_CONF) & (conf <= conf_thres)
        print(f'[Debug]filtered anchors in ({DEBUG_LOW_CONF}, {conf_thres}] (640 coords): {near.sum().item()}')

    keep = conf > conf_thres
    boxes, conf, label = boxes[keep], conf[keep], label[keep].float()
    if conf.numel() > max_nms:
        idx = conf.argsort(descending=True)[:max_nms]
        boxes, conf, label = boxes[idx], conf[idx], label[idx]
    i = torchvision.ops.nms(boxes + label[:, None] * max_wh, conf, iou_thres)[:max_det]
    return torch.cat([boxes[i], conf[i, None], label[i, None]], 1)


def scale_boxes(boxes, img0_shape, img1_shape=(MODEL_H, MODEL_W)):
    """对齐 ultralytics.utils.ops.scale_boxes: 640 坐标 -> 原图坐标, 并裁剪到图像边界"""
    h0, w0 = img0_shape[:2]
    gain = min(img1_shape[0] / h0, img1_shape[1] / w0)
    new_h, new_w = max(round(h0 * gain), 1), max(round(w0 * gain), 1)
    pad_x, pad_y = round((img1_shape[1] - new_w) / 2 - 0.1), round((img1_shape[0] - new_h) / 2 - 0.1)
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / (new_w / w0)).clamp(0, w0)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / (new_h / h0)).clamp(0, h0)
    return boxes


def draw_bboxes(image, pred):
    for x1, y1, x2, y2, conf, j in pred.tolist():
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), COLOR[int(j) % len(COLOR)], 3)
        cv2.putText(image, f'{NAMES[int(j)]} {conf:.2f}', (int(x1), int(y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    return image


def detection_post_process(savedir, box_list, cls_list, img_path):
    pred = postprocess(box_list, cls_list)
    im = cv2.imread(img_path)
    assert im is not None, f'Image Not Found {img_path}'
    scale_boxes(pred, im.shape)

    print(f'After nms, The boxes number is {pred.shape[0]}')
    print('----------------------------------------')
    for i, (x1, y1, x2, y2, conf, j) in enumerate(pred.tolist()):
        print(f'draw box {i}: x1:{int(x1)}, y1:{int(y1)}, w:{int(x2 - x1)}, h:{int(y2 - y1)}, '
              f'conf:{conf:.2f}, class_id:{int(j)} ({NAMES[int(j)]})')
    print('----------------------------------------')

    cv2.imwrite(os.path.join(savedir, 'yolo11_result.jpg'), draw_bboxes(im, pred))
    np.savetxt(os.path.join(savedir, 'result.txt'), pred.numpy(), fmt='%f')
    print(f'[Info]save processed img {savedir}/yolo11_result.jpg')
    return pred


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='yolo11 pre/post process scripts')
    parser.add_argument('--input', type=str, required=True,
                        help='pre: input image; post: sim result dir 或 .onnx(float模型对照)')
    parser.add_argument('--outpath', type=str, required=True, help='output dir')
    parser.add_argument('--pre_processing', action='store_true')
    parser.add_argument('--post_processing', action='store_true')
    parser.add_argument('--data', type=str, default=None, help='original image (for post_processing)')
    FLAGS, _ = parser.parse_known_args()

    os.makedirs(FLAGS.outpath, exist_ok=True)
    if FLAGS.pre_processing:
        preprocess(FLAGS.input, 'uint8', FLAGS.outpath)

    if FLAGS.post_processing:
        if FLAGS.input.endswith('.onnx'):
            box_list, cls_list = run_onnx(FLAGS.input, FLAGS.data)
        else:
            box_list, cls_list = load_sim_outputs(FLAGS.input)
        detection_post_process(FLAGS.outpath, box_list, cls_list, FLAGS.data)
