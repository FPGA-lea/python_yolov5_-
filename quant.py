import numpy as np
import torch
from torch.ao.quantization import QConfig, HistogramObserver, default_weight_observer

from nets.yolov5n import YoloV5n
from utils.utils import (cvtColor, get_anchors, get_classes, preprocess_input,
                         resize_image, show_config)
import cv2 as cv
#
anchors_path = 'vocdevkit_2007_train_and_val_other_file/yolo_anchors.txt'
anchors_mask = [[6, 7, 8], [3, 4, 5], [0, 1, 2]]
classes_path = "model_data/voc_classes.txt"
phi = 0
class_names, num_classes = get_classes(classes_path)
anchors, num_anchors = get_anchors(anchors_path)
#加载训练好的权重
state_dict = torch.load(r"vocdevkit_2007_train_and_val_other_file/best_epoch_weights.pth")

model_fp32 = YoloV5n(num_classes)
model_fp32.load_state_dict(state_dict)
model_fp32.float()

model_fp32.eval().fuse_model()

# model_fp32.qconfig = torch.quantization.get_default_qconfig('fbgemm')
model_fp32.qconfig = QConfig(activation=HistogramObserver.with_args(reduce_range=True),
                              weight=default_weight_observer)

model_fp32_prepared = torch.quantization.prepare(model_fp32)

img_path = "annotation——outputfile/2007_val.txt"
epoch = 1000

with open(img_path, 'r') as f:
    for i in range(epoch):
        print("epoch : " + str(i))
        path = f.readline().split()[0]
        img = cv.imread(path)

        img = cv.resize(img, (640, 640))
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        image_data  = np.expand_dims(np.transpose(preprocess_input(np.array(img, dtype='float32')), (2, 0, 1)), 0)
        images = torch.from_numpy(image_data)
        model_fp32_prepared(images)

model_int8 = torch.quantization.convert(model_fp32_prepared)
print("model int8", model_int8)

torch.jit.save(torch.jit.script(model_int8.eval()), "logs/yolov5n_quant_jit.pth".format(epoch+1))
torch.save(model_int8.state_dict(), "vocdevkit_2007_train_and_val_other_file/yolov5n_quant.pth")
