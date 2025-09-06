import numpy as np

img_path = r"E:\yolov5-v6.1-pytorch-master\npy\img_conv57.int.npy"
torch_path = r"E:\yolov5-v6.1-pytorch-master\npy\out1.int.npy"
weight_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.weight.int.npy"
img_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.scale.npy"
weight_scale_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.weight.scale.npy"
img_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\backbone.conv57.conv.zero_point.npy"
weight_zero_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.weight.zero_point.npy"

s3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.scale.npy"
z3_path = r"E:\yolov5-v6.1-pytorch-master\npy\conv1.zero_point.npy"

img = np.load(img_path)
torch_result = np.load(torch_path)
torch_temp = np.zeros((1, 75, 20, 20), dtype=int)
torch_result = np.concatenate((torch_result, torch_temp), axis=1)
weight = np.load(weight_path)
weight_temp = np.zeros((5, 256, 1, 1), dtype=int)
weight = np.concatenate((weight, weight_temp), axis=0)
img_scale = np.load(img_scale_path)
weight_scale = np.load(weight_scale_path)
img_zero = np.load(img_zero_path)
weight_zero = np.load(weight_zero_path)
bias = np.zeros(80)

img_f = img_scale * (img - img_zero)
weight_f = weight_scale * (weight - weight_zero)

s1 = np.load(img_scale_path)
s2 = np.load(weight_scale_path)
s3 = np.load(s3_path)
z1 = np.load(img_zero_path)
z2 = np.load(weight_zero_path)
z3 = np.load(z3_path)


def conv11_float(img, weight, bias, cout, cin, h, w):
    img = img[0]

    # for i in range(cout):
    #     for j in range(cin):
    d = np.zeros(cin)
    for j in range(cin):
        d[j] = img[j][0][0] * weight[1][j][0][0]
        # print("xxx" * 50)
    da = d.sum()
    da1 = d.sum() + bias[1]
    daa = (d.sum() + bias[1]) / s3 + z3
    print("xxx")


def conv11_int(img, weight, bias, cout, cin, h, w, s1, s2, s3, z1, z2, z3, en_relu=1):
    img = img[0]
    # img = img - z1
    c, h, w = img.shape
    h = 2
    da_result = np.zeros((h, w, cout))
    zz_result = np.zeros((h, w, cout))

    for i in range(0, h):
        print(i)
        for j in range(0, w):
            for co in range(cout):
                d = np.zeros(cin)
                z = np.zeros(cin)
                for ci in range(cin):
                    if i == 159:
                        print("xxx")
                    d[ci] = img[ci][i][j] * weight[co][ci][0][0]
                    z[ci] = z1 * weight[co][ci][0][0]
                da = d.sum()
                zz = z.sum()
                da_result[i][j][co] = da
                zz_result[i][j][co] = zz

    bias_t = np.expand_dims(np.expand_dims(bias, 0).repeat(w, axis=0), 0).repeat(h, axis=0)
    a = (s1 * s2 / s3) * (-zz_result) + bias_t / s3
    b = da_result * (s1 * s2 / s3)
    temp_a = da_result * (s1 * s2 / s3) + (s1 * s2 / s3) * (-zz_result) + bias_t / s3
    if en_relu:
        temp_a[temp_a < 0] = 0
    temp_c = temp_a + z3
    temp_d = np.round(temp_c)
    h, w, c = temp_d.shape
    with open("cv11_result.txt", 'w') as f:
        for i in range(h):
            for j in range(w):
                for k in range(c):
                    if i == h - 1 and j == w - 1 and k == c - 1:
                        f.write(str(int(temp_d[i][j][k])))
                    else:
                        f.write(str(int(temp_d[i][j][k])) + "\n")
    print("xxx")


def img_to_txt(img_path, img):
    img = img[0]
    c, h, w = img.shape
    zz = 0
    with open(img_path, 'w') as f:
        for i in range(h):
            for j in range(w):
                for k in range(0, c, 16):
                    if zz == 24216:
                        print("xxx")
                    zz = zz + 1
                    s1 = 0
                    s2 = 0
                    s3 = 0
                    s4 = 0
                    s5 = 0
                    s6 = 0
                    s7 = 0
                    s8 = 0
                    for z in range(2):
                        s1 |= (img[k + z][i][j] << (z * 8))
                    for z in range(2):
                        s2 |= (img[k + z + 2][i][j] << (z * 8))
                    for z in range(2):
                        s3 |= (img[k + z + 4][i][j] << (z * 8))
                    for z in range(2):
                        s4 |= (img[k + z + 6][i][j] << (z * 8))
                    for z in range(2):
                        s5 |= (img[k + z + 8][i][j] << (z * 8))
                    for z in range(2):
                        s6 |= (img[k + z + 10][i][j] << (z * 8))
                    for z in range(2):
                        s7 |= (img[k + z + 12][i][j] << (z * 8))
                    for z in range(2):
                        s8 |= (img[k + z + 14][i][j] << (z * 8))
                    hex_str1 = f"{s1:04x}"
                    hex_str2 = f"{s2:04x}"
                    hex_str3 = f"{s3:04x}"
                    hex_str4 = f"{s4:04x}"
                    hex_str5 = f"{s5:04x}"
                    hex_str6 = f"{s6:04x}"
                    hex_str7 = f"{s7:04x}"
                    hex_str8 = f"{s8:04x}"
                    f.write(
                        hex_str8 + hex_str7 + hex_str6 + hex_str5 + hex_str4 + hex_str3 + hex_str2 + hex_str1 + "\n")


def weight_to_txt(weight_path, weight):
    co, ci, _, _ = weight.shape
    with open(weight_path, 'w') as f:
        for m in range(0, co, 16):
            for k in range(0, ci, 16):
                for n in range(16):
                    f.write(
                        str(weight[m + n][k + 0][0][0]) + " " + str(weight[m + n][k + 1][0][0]) + " " + str(
                            weight[m + n][k + 2][0][0]) + " " + str(
                            weight[m + n][k + 3][0][0]) + " " + str(weight[m + n][k + 4][0][0]) + " " + str(
                            weight[m + n][k + 5][0][0]) + " " + str(
                            weight[m + n][k + 6][0][0]) + " " + str(weight[m + n][k + 7][0][0]) + " " + str(
                            weight[m + n][k + 8][0][0]) + " " + str(
                            weight[m + n][k + 9][0][0]) + " " + str(weight[m + n][k + 10][0][0]) + " " + str(
                            weight[m + n][k + 11][0][0]) + " " + str(
                            weight[m + n][k + 12][0][0]) + " " + str(weight[m + n][k + 13][0][0]) + " " + str(
                            weight[m + n][k + 14][0][0]) + " " + str(
                            weight[m + n][k + 15][0][0]) + "\n")


def bias_to_txt(bias_path, weight, s1, s2, s3, z1, z2, z3, bias):
    co, ci, _, _ = weight.shape
    bias_1 = np.zeros(co)
    for i in range(co):
        temp = np.zeros(ci)
        for j in range(ci):
            temp[j] = z1 * weight[i][j][0][0]
        bias_1[i] = temp.sum()
    bias_2 = bias / s3 - (s1 * s2 / s3) * bias_1
    k = bias_2 * (2 ** 16)
    bias_3 = np.round((bias_2 * (2 ** 16))).astype(np.int32)
    with open(bias_path, 'w') as f:
        for i in range(0, co, 2):
            f.write(str(int(bias_3[i + 1])) + " " + str(int(bias_3[i])) + "\n")


def scale_zero_to_txt(s1, s2, s3, z3):
    print(np.round(((s1 * s2 / s3) * (2 ** 16))).astype(np.int32))
    print(z3)


# conv11_float(img_f, weight_f, bias, 16, 32, 160, 160)
conv11_int(img, weight, bias, 80, 256, 20, 20, s1, s2, s3, z1, z2, z3, 0)

# img_to_txt("conv11_in_data_m.txt", img)
# weight_to_txt("weight11.txt", weight)
# bias_to_txt("bias11.txt", weight, s1, s2, s3, z1, z2, z3, bias)
# scale_zero_to_txt(s1, s2, s3, z3)

print("xxx")
