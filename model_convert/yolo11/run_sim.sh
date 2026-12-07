#前处理
cd /data/model_convert/yolo11

python3 yolo11_pre_post.py \
--input /data/dataset/bus.jpg \
--outpath /data/model_convert/yolo11/output/pre --pre_processing

#仿真推理
Knight --chip TX5326DV500 run \
--input /data/model_convert/yolo11/output/pre/model_input.bin \
--model /data/model_convert/yolo11/output/compile/yolo11s_quantize_r.tsmodel \
--save-dir /data/model_convert/yolo11/output/sim -fmt nchw

#后处理
python3 yolo11_pre_post.py \
--input  /data/model_convert/yolo11/output/sim  --outpath /data/model_convert/yolo11/output/sim \
--post_processing \
--data /data/dataset/bus.jpg

#float onnx 对照 (可选)
# python3 yolo11_pre_post.py --input /data/model_convert/yolo11/yolo11s.onnx \
# --outpath /data/model_convert/yolo11/output/onnx --post_processing --data /data/dataset/bus.jpg
