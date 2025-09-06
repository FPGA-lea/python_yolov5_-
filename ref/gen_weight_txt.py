import numpy as np
import cv2 as cv
from gen_weight_util import weight33_to_txt
from gen_weight_util import weight11_to_txt
from gen_weight_util import bias33_to_txt
from gen_weight_util import bias11_to_txt
from gen_weight_util import scale_zero_to_txt
from gen_weight_util import img_to_txt
from gen_weight_util import torch_to_txt
from gen_weight_util import conv11_param
from gen_weight_util import conv33_param
from gen_weight_util import add_param
from gen_weight_util import cat_param
from gen_weight_util import max_param
from gen_weight_util import up_param
from gen_weight_util import txt2bin

def focus(path):
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\quant.int.npy"
    torch_result = np.load(torch_path)
    # torch_temp = np.full((1, 13, 640, 640), 0, dtype=int)
    # torch_result = np.concatenate((torch_result, torch_temp), axis=1)
    torch_to_txt(path + r"\focus_torch.txt", torch_result)


def conv2(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv1.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv2.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv1.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv1.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.zero_point.npy"

    img = np.load(img_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)
    torch_result = np.load(torch_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)
    img_to_txt(path + r"\conv2_in_data.txt", img)
    torch_to_txt(path + r"\conv2_torch.txt", torch_result)
    weight33_to_txt(path + r"\conv2_weight.txt", weight)
    bias33_to_txt(path + r"\conv2_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero2.txt", s1, s2, s3, z1, z3)
    conv33_param(path + r"\conv2_param.txt", img, torch_result, weight)


def conv3(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv2.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv3.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.zero_point.npy"

    img = np.load(img_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)
    torch_result = np.load(torch_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv3_in_data.txt", img)
    torch_to_txt(path + r"\conv3_torch.txt", torch_result)
    weight11_to_txt(path + r"\conv3_weight.txt", weight)
    bias11_to_txt(path + r"\conv3_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero3.txt", s1, s2, s3, z1, z3)
    conv11_param(path + r"\conv3_param.txt", img, torch_result, weight)


def conv4(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv2.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv4.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv2.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv4_in_data.txt", img)
    weight11_to_txt(path + r"\conv4_weight.txt", weight)
    bias11_to_txt(path + r"\conv4_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero4.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv4_torch.txt", torch_result)
    conv11_param(path + r"\conv4_param.txt", img, torch_result, weight)


def conv5(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv3.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv5.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv5_in_data.txt", img)
    weight11_to_txt(path + r"\conv5_weight.txt", weight)
    bias11_to_txt(path + r"\conv5_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero5.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv5_torch.txt", torch_result)
    conv11_param(path + r"\conv5_param.txt", img, torch_result, weight)


def conv6(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv5.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv6.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv5.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv6_in_data.txt", img)
    weight33_to_txt(path + r"\conv6_weight.txt", weight)
    bias33_to_txt(path + r"\conv6_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero6.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv6_torch.txt", torch_result)
    conv33_param(path + r"\conv6_param.txt", img, torch_result, weight)


def add0(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv3.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv6.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv3.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv6.conv.zero_point.npy"
    add_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add0.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\add0.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(add_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\add_in_data_0.txt", img_0)
    img_to_txt(path + r"\add_in_data_1.txt", img_1)
    add_param(path + r"\add_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\add0.txt", torch_result)


def cat0(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\add0.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv4.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add0.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add0.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv4.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat0.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat0.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat0.txt", torch_result)


def conv7(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat0.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv7.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat0.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat0.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv7_in_data.txt", img)
    weight11_to_txt(path + r"\conv7_weight.txt", weight)
    bias11_to_txt(path + r"\conv7_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero7.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv7_torch.txt", torch_result)
    conv11_param(path + r"\conv7_param.txt", img, torch_result, weight)


def conv8(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv7.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv8.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv7.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv8_in_data.txt", img)
    weight33_to_txt(path + r"\conv8_weight.txt", weight)
    bias33_to_txt(path + r"\conv8_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero8.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv8_torch.txt", torch_result)
    conv33_param(path + r"\conv8_param.txt", img, torch_result, weight)


def conv9(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv8.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv9.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv9_in_data.txt", img)
    weight11_to_txt(path + r"\conv9_weight.txt", weight)
    bias11_to_txt(path + r"\conv9_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero9.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv9_torch.txt", torch_result)
    conv11_param(path + r"\conv9_param.txt", img, torch_result, weight)


def conv10(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv8.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv10.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv8.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv10_in_data.txt", img)
    weight11_to_txt(path + r"\conv10_weight.txt", weight)
    bias11_to_txt(path + r"\conv10_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero10.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv10_torch.txt", torch_result)
    conv11_param(path + r"\conv10_param.txt", img, torch_result, weight)


def conv11(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv9.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv11.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv11_in_data.txt", img)
    weight11_to_txt(path + r"\conv11_weight.txt", weight)
    bias11_to_txt(path + r"\conv11_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero11.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv11_torch.txt", torch_result)
    conv11_param(path + r"\conv11_param.txt", img, torch_result, weight)


def conv12(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv11.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv12.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv11.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv12_in_data.txt", img)
    weight33_to_txt(path + r"\conv12_weight.txt", weight)
    bias33_to_txt(path + r"\conv12_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero12.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv12_torch.txt", torch_result)
    conv33_param(path + r"\conv12_param.txt", img, torch_result, weight)


def add1(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv12.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv9.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv12.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv9.conv.zero_point.npy"
    add_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add1.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\add1.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(add_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\add_in_data_0.txt", img_0)
    img_to_txt(path + r"\add_in_data_1.txt", img_1)
    add_param(path + r"\add_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\add1.txt", torch_result)


def conv13(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\add1.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv13.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add1.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add1.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv13_in_data.txt", img)
    weight11_to_txt(path + r"\conv13_weight.txt", weight)
    bias11_to_txt(path + r"\conv13_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero13.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv13_torch.txt", torch_result)
    conv11_param(path + r"\conv13_param.txt", img, torch_result, weight)


def conv14(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv13.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv14.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv13.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv14_in_data.txt", img)
    weight33_to_txt(path + r"\conv14_weight.txt", weight)
    bias33_to_txt(path + r"\conv14_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero14.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv14_torch.txt", torch_result)
    conv33_param(path + r"\conv14_param.txt", img, torch_result, weight)


def add2(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv14.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\add1.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv14.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add1.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add1.zero_point.npy"
    add_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add2.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\add2.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(add_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\add_in_data_0.txt", img_0)
    img_to_txt(path + r"\add_in_data_1.txt", img_1)
    add_param(path + r"\add_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\add2.txt", torch_result)


def cat1(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\add2.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv10.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add2.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add2.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv10.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat1.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat1.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat1.txt", torch_result)


def conv15(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat1.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv15.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat1.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat1.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv15_in_data.txt", img)
    weight11_to_txt(path + r"\conv15_weight.txt", weight)
    bias11_to_txt(path + r"\conv15_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero15.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv15_torch.txt", torch_result)
    conv11_param(path + r"\conv15_param.txt", img, torch_result, weight)


def conv16(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv15.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv16.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv16_in_data.txt", img)
    weight33_to_txt(path + r"\conv16_weight.txt", weight)
    bias33_to_txt(path + r"\conv16_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero16.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv16_torch.txt", torch_result)
    conv33_param(path + r"\conv16_param.txt", img, torch_result, weight)


def conv17(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv16.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv17.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv17_in_data.txt", img)
    weight11_to_txt(path + r"\conv17_weight.txt", weight)
    bias11_to_txt(path + r"\conv17_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero17.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv17_torch.txt", torch_result)
    conv11_param(path + r"\conv17_param.txt", img, torch_result, weight)


def conv18(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv16.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv18.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv16.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv18_in_data.txt", img)
    weight11_to_txt(path + r"\conv18_weight.txt", weight)
    bias11_to_txt(path + r"\conv18_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero18.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv18_torch.txt", torch_result)
    conv11_param(path + r"\conv18_param.txt", img, torch_result, weight)


def conv19(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv17.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv19.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv19_in_data.txt", img)
    weight11_to_txt(path + r"\conv19_weight.txt", weight)
    bias11_to_txt(path + r"\conv19_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero19.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv19_torch.txt", torch_result)
    conv11_param(path + r"\conv19_param.txt", img, torch_result, weight)


def conv20(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv19.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv20.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv19.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv20_in_data.txt", img)
    weight33_to_txt(path + r"\conv20_weight.txt", weight)
    bias33_to_txt(path + r"\conv20_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero20.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv20_torch.txt", torch_result)
    conv33_param(path + r"\conv20_param.txt", img, torch_result, weight)


def add3(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv20.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv17.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv20.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv17.conv.zero_point.npy"
    add_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add3.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\add3.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(add_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\add_in_data_0.txt", img_0)
    img_to_txt(path + r"\add_in_data_1.txt", img_1)
    add_param(path + r"\add_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\add3.txt", torch_result)


def conv21(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\add3.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv21.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add3.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add3.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv21_in_data.txt", img)
    weight11_to_txt(path + r"\conv21_weight.txt", weight)
    bias11_to_txt(path + r"\conv21_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero21.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv21_torch.txt", torch_result)
    conv11_param(path + r"\conv21_param.txt", img, torch_result, weight)


def conv22(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv21.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv22.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv21.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv22_in_data.txt", img)
    weight33_to_txt(path + r"\conv22_weight.txt", weight)
    bias33_to_txt(path + r"\conv22_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero22.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv22_torch.txt", torch_result)
    conv33_param(path + r"\conv22_param.txt", img, torch_result, weight)


def add4(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv22.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\add3.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv22.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add3.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add3.zero_point.npy"
    add_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add4.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\add4.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(add_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\add_in_data_0.txt", img_0)
    img_to_txt(path + r"\add_in_data_1.txt", img_1)
    add_param(path + r"\add_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\add4.txt", torch_result)


def conv23(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\add4.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv23.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add4.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add4.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv23_in_data.txt", img)
    weight11_to_txt(path + r"\conv23_weight.txt", weight)
    bias11_to_txt(path + r"\conv23_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero23.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv23_torch.txt", torch_result)
    conv11_param(path + r"\conv23_param.txt", img, torch_result, weight)


def conv24(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv23.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv24.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv23.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv24_in_data.txt", img)
    weight33_to_txt(path + r"\conv24_weight.txt", weight)
    bias33_to_txt(path + r"\conv24_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero24.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv24_torch.txt", torch_result)
    conv33_param(path + r"\conv24_param.txt", img, torch_result, weight)


def add5(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv24.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\add4.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv24.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add4.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add4.zero_point.npy"
    add_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add5.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\add5.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(add_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\add_in_data_0.txt", img_0)
    img_to_txt(path + r"\add_in_data_1.txt", img_1)
    add_param(path + r"\add_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\add5.txt", torch_result)


def cat2(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\add5.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv18.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add5.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add5.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv18.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat2.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat2.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat2.txt", torch_result)


def conv25(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat2.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv25.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat2.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat2.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv25_in_data.txt", img)
    weight11_to_txt(path + r"\conv25_weight.txt", weight)
    bias11_to_txt(path + r"\conv25_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero25.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv25_torch.txt", torch_result)
    conv11_param(path + r"\conv25_param.txt", img, torch_result, weight)


def conv26(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv25.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv26.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv26_in_data.txt", img)
    weight33_to_txt(path + r"\conv26_weight.txt", weight)
    bias33_to_txt(path + r"\conv26_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero26.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv26_torch.txt", torch_result)
    conv33_param(path + r"\conv26_param.txt", img, torch_result, weight)


def conv27(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv26.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv27.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv27_in_data.txt", img)
    weight11_to_txt(path + r"\conv27_weight.txt", weight)
    bias11_to_txt(path + r"\conv27_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero27.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv27_torch.txt", torch_result)
    conv11_param(path + r"\conv27_param.txt", img, torch_result, weight)


def conv28(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv26.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv28.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv26.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv28_in_data.txt", img)
    weight11_to_txt(path + r"\conv28_weight.txt", weight)
    bias11_to_txt(path + r"\conv28_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero28.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv28_torch.txt", torch_result)
    conv11_param(path + r"\conv28_param.txt", img, torch_result, weight)


def conv29(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv27.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv29.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv29_in_data.txt", img)
    weight11_to_txt(path + r"\conv29_weight.txt", weight)
    bias11_to_txt(path + r"\conv29_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero29.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv29_torch.txt", torch_result)
    conv11_param(path + r"\conv29_param.txt", img, torch_result, weight)


def conv30(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv29.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv30.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv29.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv30_in_data.txt", img)
    weight33_to_txt(path + r"\conv30_weight.txt", weight)
    bias33_to_txt(path + r"\conv30_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero30.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv30_torch.txt", torch_result)
    conv33_param(path + r"\conv30_param.txt", img, torch_result, weight)


def add6(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv30.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv27.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv30.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv27.conv.zero_point.npy"
    add_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add6.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\add6.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(add_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\add_in_data_0.txt", img_0)
    img_to_txt(path + r"\add_in_data_1.txt", img_1)
    add_param(path + r"\add_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\add6.txt", torch_result)


def cat3(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\add6.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv28.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add6.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_add6.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv28.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat3.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat3.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat3.txt", torch_result)


def conv31(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat3.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv31.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat3.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat3.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv31_in_data.txt", img)
    weight11_to_txt(path + r"\conv31_weight.txt", weight)
    bias11_to_txt(path + r"\conv31_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero31.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv31_torch.txt", torch_result)
    conv11_param(path + r"\conv31_param.txt", img, torch_result, weight)


def conv32(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv31.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv32.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv31.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv32_in_data.txt", img)
    weight11_to_txt(path + r"\conv32_weight.txt", weight)
    bias11_to_txt(path + r"\conv32_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero32.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv32_torch.txt", torch_result)
    conv11_param(path + r"\conv32_param.txt", img, torch_result, weight)


def max1(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv32.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\max1.int.npy"
    img = np.load(img_path)
    torch_result = np.load(torch_path)
    img_to_txt(path + r"\max_in_data.txt", img)
    torch_to_txt(path + r"\max_torch.txt", torch_result)
    max_param(path + r"\max_param.txt", img)


def max2(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\max1.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\max2.int.npy"
    img = np.load(img_path)
    torch_result = np.load(torch_path)
    img_to_txt(path + r"\max_in_data.txt", img)
    torch_to_txt(path + r"\max_torch.txt", torch_result)
    max_param(path + r"\max_param.txt", img)


def max3(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\max2.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\max3.int.npy"
    img = np.load(img_path)
    torch_result = np.load(torch_path)
    img_to_txt(path + r"\max_in_data.txt", img)
    torch_to_txt(path + r"\max_torch.txt", torch_result)
    max_param(path + r"\max_param.txt", img)


def cat4_1(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv32.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\max1.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat4.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat4.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    torch_result = torch_result[:, :256, :, :]
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat4.txt", torch_result)


def cat4_2(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\max2.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\max3.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv32.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat4.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat4.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    torch_result = torch_result[:, 256:, :, :]
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat4.txt", torch_result)


def cat4_3(path):
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat4.int.npy"

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", torch_result[:, :256, :, :])
    img_to_txt(path + r"\cat_in_data_1.txt", torch_result[:, 256:, :, :])
    cat_param(path + r"\cat_param.txt", torch_result[:, 256:, :, :], 1, 1, 1, 0, 0)
    torch_to_txt(path + r"\cat4.txt", torch_result)


def conv33(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat4.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv33.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat4.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat4.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv33_in_data.txt", img)
    weight11_to_txt(path + r"\conv33_weight.txt", weight)
    bias11_to_txt(path + r"\conv33_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero33.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv33_torch.txt", torch_result)
    conv11_param(path + r"\conv33_param.txt", img, torch_result, weight)


def conv34(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv33.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv34.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv33.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv34_in_data.txt", img)
    weight11_to_txt(path + r"\conv34_weight.txt", weight)
    bias11_to_txt(path + r"\conv34_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero34.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv34_torch.txt", torch_result)
    conv11_param(path + r"\conv34_param.txt", img, torch_result, weight)


def up0(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv34.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\upsample_0.int.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)

    img_to_txt(path + r"\up_in_data.txt", img)
    torch_to_txt(path + r"\up_torch.txt", torch_result)
    up_param(path + r"\up_param.txt", img)


def cat5(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\upsample_0.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv25.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv25.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat5.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat5.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat5.txt", torch_result)


def conv35(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat5.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv35.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat5.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat5.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv35_in_data.txt", img)
    weight11_to_txt(path + r"\conv35_weight.txt", weight)
    bias11_to_txt(path + r"\conv35_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero35.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv35_torch.txt", torch_result)
    conv11_param(path + r"\conv35_param.txt", img, torch_result, weight)


def conv36(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat5.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv36.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat5.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat5.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv36_in_data.txt", img)
    weight11_to_txt(path + r"\conv36_weight.txt", weight)
    bias11_to_txt(path + r"\conv36_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero36.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv36_torch.txt", torch_result)
    conv11_param(path + r"\conv36_param.txt", img, torch_result, weight)


def conv37(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv35.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv37.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv35.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv37_in_data.txt", img)
    weight11_to_txt(path + r"\conv37_weight.txt", weight)
    bias11_to_txt(path + r"\conv37_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero37.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv37_torch.txt", torch_result)
    conv11_param(path + r"\conv37_param.txt", img, torch_result, weight)


def conv38(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv37.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv38.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv37.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv38_in_data.txt", img)
    weight33_to_txt(path + r"\conv38_weight.txt", weight)
    bias33_to_txt(path + r"\conv38_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero38.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv38_torch.txt", torch_result)
    conv33_param(path + r"\conv38_param.txt", img, torch_result, weight)


def cat6(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv38.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv36.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv38.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv36.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat6.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat6.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat6.txt", torch_result)


def conv39(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat6.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv39.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat6.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat6.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv39_in_data.txt", img)
    weight11_to_txt(path + r"\conv39_weight.txt", weight)
    bias11_to_txt(path + r"\conv39_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero39.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv39_torch.txt", torch_result)
    conv11_param(path + r"\conv39_param.txt", img, torch_result, weight)


def conv40(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv39.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv40.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv39.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv40_in_data.txt", img)
    weight11_to_txt(path + r"\conv40_weight.txt", weight)
    bias11_to_txt(path + r"\conv40_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero40.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv40_torch.txt", torch_result)
    conv11_param(path + r"\conv40_param.txt", img, torch_result, weight)


def up1(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv40.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\upsample_1.int.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)

    img_to_txt(path + r"\up_in_data.txt", img)
    torch_to_txt(path + r"\up_torch.txt", torch_result)
    up_param(path + r"\up_param.txt", img)


def cat7(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\upsample_1.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv15.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv15.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat7.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat7.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat7.txt", torch_result)


def conv41(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat7.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv41.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat7.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat7.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv41_in_data.txt", img)
    weight11_to_txt(path + r"\conv41_weight.txt", weight)
    bias11_to_txt(path + r"\conv41_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero41.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv41_torch.txt", torch_result)
    conv11_param(path + r"\conv41_param.txt", img, torch_result, weight)


def conv42(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat7.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv42.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat7.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat7.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv42_in_data.txt", img)
    weight11_to_txt(path + r"\conv42_weight.txt", weight)
    bias11_to_txt(path + r"\conv42_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero42.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv42_torch.txt", torch_result)
    conv11_param(path + r"\conv42_param.txt", img, torch_result, weight)


def conv43(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv41.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv43.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv41.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv43_in_data.txt", img)
    weight11_to_txt(path + r"\conv43_weight.txt", weight)
    bias11_to_txt(path + r"\conv43_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero43.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv43_torch.txt", torch_result)
    conv11_param(path + r"\conv43_param.txt", img, torch_result, weight)


def conv44(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv43.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv44.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv43.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv44_in_data.txt", img)
    weight33_to_txt(path + r"\conv44_weight.txt", weight)
    bias33_to_txt(path + r"\conv44_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero44.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv44_torch.txt", torch_result)
    conv33_param(path + r"\conv44_param.txt", img, torch_result, weight)


def cat8(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv44.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv42.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv44.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv42.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat8.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat8.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat8.txt", torch_result)


def conv45(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat8.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv45.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat8.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat8.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv45_in_data.txt", img)
    weight11_to_txt(path + r"\conv45_weight.txt", weight)
    bias11_to_txt(path + r"\conv45_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero45.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv45_torch.txt", torch_result)
    conv11_param(path + r"\conv45_param.txt", img, torch_result, weight)


def conv46(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv45.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv46.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv46_in_data.txt", img)
    weight33_to_txt(path + r"\conv46_weight.txt", weight)
    bias33_to_txt(path + r"\conv46_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero46.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv46_torch.txt", torch_result)
    conv33_param(path + r"\conv46_param.txt", img, torch_result, weight)


def cat9(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv46.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv40.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv46.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv40.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat9.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat9.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat9.txt", torch_result)


def conv47(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat9.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv47.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat9.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat9.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv47_in_data.txt", img)
    weight11_to_txt(path + r"\conv47_weight.txt", weight)
    bias11_to_txt(path + r"\conv47_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero47.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv47_torch.txt", torch_result)
    conv11_param(path + r"\conv47_param.txt", img, torch_result, weight)


def conv48(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat9.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv48.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat9.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat9.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv48_in_data.txt", img)
    weight11_to_txt(path + r"\conv48_weight.txt", weight)
    bias11_to_txt(path + r"\conv48_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero48.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv48_torch.txt", torch_result)
    conv11_param(path + r"\conv48_param.txt", img, torch_result, weight)


def conv49(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv47.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv49.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv47.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv49_in_data.txt", img)
    weight11_to_txt(path + r"\conv49_weight.txt", weight)
    bias11_to_txt(path + r"\conv49_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero49.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv49_torch.txt", torch_result)
    conv11_param(path + r"\conv49_param.txt", img, torch_result, weight)


def conv50(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv49.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv50.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv49.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv50_in_data.txt", img)
    weight33_to_txt(path + r"\conv50_weight.txt", weight)
    bias33_to_txt(path + r"\conv50_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero50.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv50_torch.txt", torch_result)
    conv33_param(path + r"\conv50_param.txt", img, torch_result, weight)


def cat10(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv50.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv48.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv50.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv48.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat10.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat10.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat10.txt", torch_result)


def conv51(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat10.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv51.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat10.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat10.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv51_in_data.txt", img)
    weight11_to_txt(path + r"\conv51_weight.txt", weight)
    bias11_to_txt(path + r"\conv51_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero51.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv51_torch.txt", torch_result)
    conv11_param(path + r"\conv51_param.txt", img, torch_result, weight)


def conv52(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv51.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv52.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv52_in_data.txt", img)
    weight33_to_txt(path + r"\conv52_weight.txt", weight)
    bias33_to_txt(path + r"\conv52_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero52.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv52_torch.txt", torch_result)
    conv33_param(path + r"\conv52_param.txt", img, torch_result, weight)


def cat11(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv52.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv34.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv52.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv34.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat11.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat11.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat11.txt", torch_result)


def conv53(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat11.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv53.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat11.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat11.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv53_in_data.txt", img)
    weight11_to_txt(path + r"\conv53_weight.txt", weight)
    bias11_to_txt(path + r"\conv53_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero53.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv53_torch.txt", torch_result)
    conv11_param(path + r"\conv53_param.txt", img, torch_result, weight)


def conv54(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat11.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv54.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat11.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat11.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv54_in_data.txt", img)
    weight11_to_txt(path + r"\conv54_weight.txt", weight)
    bias11_to_txt(path + r"\conv54_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero54.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv54_torch.txt", torch_result)
    conv11_param(path + r"\conv54_param.txt", img, torch_result, weight)


def conv55(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv53.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv55.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv53.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv55_in_data.txt", img)
    weight11_to_txt(path + r"\conv55_weight.txt", weight)
    bias11_to_txt(path + r"\conv55_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero55.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv55_torch.txt", torch_result)
    conv11_param(path + r"\conv55_param.txt", img, torch_result, weight)


def conv56(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv55.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv56.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv55.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv56_in_data.txt", img)
    weight33_to_txt(path + r"\conv56_weight.txt", weight)
    bias33_to_txt(path + r"\conv56_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero56.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv56_torch.txt", torch_result)
    conv33_param(path + r"\conv56_param.txt", img, torch_result, weight)


def cat12(path):
    img_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv56.int.npy"
    img_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv54.int.npy"
    img_scale_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.scale.npy"
    img_zero_path_0 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv56.conv.zero_point.npy"
    img_scale_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.scale.npy"
    img_zero_path_1 = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv54.conv.zero_point.npy"
    cat_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat12.scale.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat12.int.npy"
    img_0 = np.load(img_path_0)
    img_1 = np.load(img_path_1)
    s0 = np.load(img_scale_path_0)
    s1 = np.load(img_scale_path_1)
    s2 = np.load(cat_scale_path)
    z0 = np.load(img_zero_path_0)
    z1 = np.load(img_zero_path_1)

    torch_result = np.load(torch_path)
    img_to_txt(path + r"\cat_in_data_0.txt", img_0)
    img_to_txt(path + r"\cat_in_data_1.txt", img_1)
    cat_param(path + r"\cat_param.txt", img_0, s0, s1, s2, z0, z1)
    torch_to_txt(path + r"\cat12.txt", torch_result)


def conv57(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\cat12.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv57.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat12.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.float_fun_cat12.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.weight.zero_point.npy"
    bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)
    weight = np.load(weight_path)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.load(bias_path)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)

    img_to_txt(path + r"\conv57_in_data.txt", img)
    weight11_to_txt(path + r"\conv57_weight.txt", weight)
    bias11_to_txt(path + r"\conv57_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero57.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\conv57_torch.txt", torch_result)
    conv11_param(path + r"\conv57_param.txt", img, torch_result, weight)


def out1(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv57.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\out1.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.weight.zero_point.npy"
    # bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)

    weight = np.load(weight_path)
    weight_temp = np.zeros((5, 256, 1, 1), dtype=int)
    weight = np.concatenate((weight, weight_temp), axis=0)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.zeros(80, dtype=int)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)
    torch_temp = np.full((1, 5, 20, 20), z3, dtype=int)
    torch_result = np.concatenate((torch_result, torch_temp), axis=1)

    img_to_txt(path + r"\out1_in_data.txt", img)
    weight11_to_txt(path + r"\out1_weight.txt", weight)
    bias11_to_txt(path + r"\out1_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero_out1.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\out1_torch.txt", torch_result)
    conv11_param(path + r"\out1_param.txt", img, torch_result, weight)


def out2(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv51.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\out2.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv2.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv2.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv51.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv2.weight.zero_point.npy"
    # bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv2.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv2.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)

    weight = np.load(weight_path)
    weight_temp = np.zeros((5, 128, 1, 1), dtype=int)
    weight = np.concatenate((weight, weight_temp), axis=0)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.zeros(80, dtype=int)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)
    torch_temp = np.full((1, 5, 40, 40), z3, dtype=int)
    torch_result = np.concatenate((torch_result, torch_temp), axis=1)

    img_to_txt(path + r"\out2_in_data.txt", img)
    weight11_to_txt(path + r"\out2_weight.txt", weight)
    bias11_to_txt(path + r"\out2_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero_out2.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\out2_torch.txt", torch_result)
    conv11_param(path + r"\out2_param.txt", img, torch_result, weight)


def out3(path):
    img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv45.int.npy"
    torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\out3.int.npy"
    weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv3.weight.int.npy"
    img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.scale.npy"
    weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv3.weight.scale.npy"
    img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv45.conv.zero_point.npy"
    weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv3.weight.zero_point.npy"
    # bias_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.bias.npy"

    s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv3.scale.npy"
    z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv3.zero_point.npy"

    img = np.load(img_path)
    torch_result = np.load(torch_path)

    weight = np.load(weight_path)
    weight_temp = np.zeros((5, 64, 1, 1), dtype=int)
    weight = np.concatenate((weight, weight_temp), axis=0)
    img_scale = np.load(img_scale_path)
    weight_scale = np.load(weight_scale_path)
    img_zero = np.load(img_zero_path)
    weight_zero = np.load(weight_zero_path)
    bias = np.zeros(80, dtype=int)

    s1 = np.load(img_scale_path)
    s2 = np.load(weight_scale_path)
    s3 = np.load(s3_path)
    z1 = np.load(img_zero_path)
    z2 = np.load(weight_zero_path)
    z3 = np.load(z3_path)
    torch_temp = np.full((1, 5, 80, 80), z3, dtype=int)
    torch_result = np.concatenate((torch_result, torch_temp), axis=1)

    img_to_txt(path + r"\out3_in_data.txt", img)
    weight11_to_txt(path + r"\out3_weight.txt", weight)
    bias11_to_txt(path + r"\out3_weight.txt", weight, s1, s2, s3, z1, z2, z3, bias)
    scale_zero_to_txt(path + r"\scale_zero_out3.txt", s1, s2, s3, z1, z3)
    torch_to_txt(path + r"\out3_torch.txt", torch_result)
    conv11_param(path + r"\out3_param.txt", img, torch_result, weight)


def gen_fpga_weight():
    for i in range(2, 58):
        txt2bin(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv" + str(i) + r"\conv" + str(i) + r"_weight.txt",
                r"E:\yolov5-v6.1-pytorch-master\ref\txt\weight_bin\conv" + str(i) + r"_weight.bin")
    txt2bin(r"E:\yolov5-v6.1-pytorch-master\ref\txt\out1\out1_weight.txt",
            r"E:\yolov5-v6.1-pytorch-master\ref\txt\weight_bin\out1_weight.bin")
    txt2bin(r"E:\yolov5-v6.1-pytorch-master\ref\txt\out2\out2_weight.txt",
            r"E:\yolov5-v6.1-pytorch-master\ref\txt\weight_bin\out2_weight.bin")
    txt2bin(r"E:\yolov5-v6.1-pytorch-master\ref\txt\out3\out3_weight.txt",
            r"E:\yolov5-v6.1-pytorch-master\ref\txt\weight_bin\out3_weight.bin")


def gen_fpga_img(img_path):

    quant_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\quant.scale.npy"
    quant_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\quant.zero_point.npy"

    img = cv.imread(img_path)
    img = cv.resize(img, (640, 640),cv.INTER_CUBIC)
    img = cv.cvtColor(img,cv.COLOR_BGR2RGB)

    img = img / 255

    quant_scale = np.load(quant_scale_path)
    quant_zero = np.load(quant_zero_path)

    img = (img - quant_zero)/quant_scale

    img = np.round(img)
    img = img.astype(np.uint8)
    torch_result = np.transpose(img, (2, 0, 1))
    # torch_temp = np.full((13, 640, 640), 0, dtype=int)
    # torch_result = np.concatenate((img, torch_temp), axis=0)
    torch_result = np.expand_dims(torch_result, 0)
    torch_to_txt(r"E:\yolov5-v6.1-pytorch-master\ref\txt\focus" + r"\focus_torch_img.txt", torch_result)
    print("xxx")


img_path = r"E:\yolov5-v6.1-pytorch-master\img\street.jpg"
# # gen_fpga_weight()
gen_fpga_img(img_path)
focus(r"E:\yolov5-v6.1-pytorch-master\ref\txt\focus")
# conv2(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv2")
# conv3(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv3")
# conv4(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv4")
# conv5(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv5")
# conv6(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv6")
# add0(r"E:\yolov5-v6.1-pytorch-master\ref\txt\add0")
# cat0(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat0")
# conv7(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv7")
# conv8(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv8")
# conv9(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv9")
# conv10(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv10")
# conv11(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv11")
# conv12(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv12")
# add1(r"E:\yolov5-v6.1-pytorch-master\ref\txt\add1")
# conv13(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv13")
# conv14(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv14")
# add2(r"E:\yolov5-v6.1-pytorch-master\ref\txt\add2")
# cat1(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat1")
# conv15(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv15")
# conv16(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv16")
# conv17(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv17")
# conv18(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv18")
# conv19(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv19")
# conv20(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv20")
# add3(r"E:\yolov5-v6.1-pytorch-master\ref\txt\add3")
# conv21(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv21")
# conv22(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv22")
# add4(r"E:\yolov5-v6.1-pytorch-master\ref\txt\add4")
# conv23(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv23")
# conv24(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv24")
# add5(r"E:\yolov5-v6.1-pytorch-master\ref\txt\add5")
# cat2(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat2")
# conv25(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv25")
# conv26(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv26")
# conv27(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv27")
# conv28(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv28")
# conv29(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv29")
# conv30(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv30")
# add6(r"E:\yolov5-v6.1-pytorch-master\ref\txt\add6")
# cat3(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat3")
# conv31(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv31")
# conv32(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv32")
# max1(r"E:\yolov5-v6.1-pytorch-master\ref\txt\max1")
# max2(r"E:\yolov5-v6.1-pytorch-master\ref\txt\max2")
# max3(r"E:\yolov5-v6.1-pytorch-master\ref\txt\max3")
# cat4_1(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat4_1")
# cat4_2(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat4_2")
# cat4_3(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat4_3")
# conv33(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv33")
# conv34(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv34")
# up0(r"E:\yolov5-v6.1-pytorch-master\ref\txt\up0")
# cat5(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat5")
# conv35(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv35")
# conv36(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv36")
# conv37(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv37")
# conv38(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv38")
# cat6(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat6")
# conv39(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv39")
# conv40(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv40")
# up1(r"E:\yolov5-v6.1-pytorch-master\ref\txt\up1")
# cat7(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat7")
# conv41(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv41")
# conv42(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv42")
# conv43(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv43")
# conv44(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv44")
# cat8(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat8")
# conv45(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv45")
# conv46(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv46")
# cat9(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat9")
# conv47(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv47")
# conv48(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv48")
# conv49(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv49")
# conv50(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv50")
# cat10(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat10")
# conv51(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv51")
# conv52(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv52")
# cat11(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat11")
# conv53(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv53")
# conv54(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv54")
# conv55(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv55")
# conv56(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv56")
# cat12(r"E:\yolov5-v6.1-pytorch-master\ref\txt\cat12")
# conv57(r"E:\yolov5-v6.1-pytorch-master\ref\txt\conv57")
# out1(r"E:\yolov5-v6.1-pytorch-master\ref\txt\out1")
# out2(r"E:\yolov5-v6.1-pytorch-master\ref\txt\out2")
# out3(r"E:\yolov5-v6.1-pytorch-master\ref\txt\out3")
