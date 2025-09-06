import numpy as np


def weight33_to_txt(weight_path, weight):
    co, ci, _, _ = weight.shape
    with open(weight_path, 'w') as f:
        for i in range(3):
            for j in range(3):
                for m in range(0, co, 8):
                    for k in range(0, ci, 16):
                        for n in range(8):
                            s1 = 0
                            s2 = 0
                            s3 = 0
                            s4 = 0
                            s5 = 0
                            s6 = 0
                            s7 = 0
                            s8 = 0
                            for z in range(2):
                                s1 |= ((weight[m + n][k + z + 0][i][j] & 0xff) << (z * 8))
                            for z in range(2):
                                s2 |= ((weight[m + n][k + z + 2][i][j] & 0xff) << (z * 8))
                            for z in range(2):
                                s3 |= ((weight[m + n][k + z + 4][i][j] & 0xff) << (z * 8))
                            for z in range(2):
                                s4 |= ((weight[m + n][k + z + 6][i][j] & 0xff) << (z * 8))
                            for z in range(2):
                                s5 |= ((weight[m + n][k + z + 8][i][j] & 0xff) << (z * 8))
                            for z in range(2):
                                s6 |= ((weight[m + n][k + z + 10][i][j] & 0xff) << (z * 8))
                            for z in range(2):
                                s7 |= ((weight[m + n][k + z + 12][i][j] & 0xff) << (z * 8))
                            for z in range(2):
                                s8 |= ((weight[m + n][k + z + 14][i][j] & 0xff) << (z * 8))
                            hex_str1 = f"{s1:04x}"
                            hex_str2 = f"{s2:04x}"
                            hex_str3 = f"{s3:04x}"
                            hex_str4 = f"{s4:04x}"
                            hex_str5 = f"{s5:04x}"
                            hex_str6 = f"{s6:04x}"
                            hex_str7 = f"{s7:04x}"
                            hex_str8 = f"{s8:04x}"
                            f.write(hex_str8 + hex_str7 + hex_str6 + hex_str5 + hex_str4 + hex_str3 + hex_str2 + hex_str1 + "\n")
                            # f.write(
                            #     str(weight[m + n][k + 0][i][j]) + " " + str(weight[m + n][k + 1][i][j]) + " " + str(
                            #         weight[m + n][k + 2][i][j]) + " " + str(
                            #         weight[m + n][k + 3][i][j]) + " " + str(weight[m + n][k + 4][i][j]) + " " + str(
                            #         weight[m + n][k + 5][i][j]) + " " + str(
                            #         weight[m + n][k + 6][i][j]) + " " + str(weight[m + n][k + 7][i][j]) + " " + str(
                            #         weight[m + n][k + 8][i][j]) + " " + str(
                            #         weight[m + n][k + 9][i][j]) + " " + str(weight[m + n][k + 10][i][j]) + " " + str(
                            #         weight[m + n][k + 11][i][j]) + " " + str(
                            #         weight[m + n][k + 12][i][j]) + " " + str(weight[m + n][k + 13][i][j]) + " " + str(
                            #         weight[m + n][k + 14][i][j]) + " " + str(
                            #         weight[m + n][k + 15][i][j]) + "\n")


def bias33_to_txt(bias_path, weight, s1, s2, s3, z1, z2, z3, bias):
    co, ci, _, _ = weight.shape
    bias_1 = np.zeros(co)
    for i in range(co):
        temp = np.zeros(ci)
        for j in range(ci):
            temp[j] = z1 * weight[i][j][0][0] + z1 * weight[i][j][0][1] + \
                      z1 * weight[i][j][0][2] + z1 * weight[i][j][1][0] + \
                      z1 * weight[i][j][1][1] + z1 * weight[i][j][1][2] + \
                      z1 * weight[i][j][2][0] + z1 * weight[i][j][2][1] + \
                      z1 * weight[i][j][2][2]
        bias_1[i] = temp.sum()
    bias_2 = bias / s3 - (s1 * s2 / s3) * bias_1
    k = bias_2 * (2 ** 16)
    bias_3 = np.round((bias_2 * (2 ** 16))).astype(np.int32)
    with open(bias_path, 'a') as f:
        for i in range(co):
            hex_str1 = f"{bias_3[i] & 0xffffffff:032x}"
            if i == co - 1:
                f.write(hex_str1)
            else:
                f.write(hex_str1 + "\n")
            # f.write(str(int(bias_3[i])) + "\n")


def bias11_to_txt(bias_path, weight, s1, s2, s3, z1, z2, z3, bias):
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
    with open(bias_path, 'a') as f:
        for i in range(0, co, 2):
            hex_str1 = f"{bias_3[i] & 0xffffffff:016x}"
            hex_str2 = f"{bias_3[i + 1] & 0xffffffff:016x}"
            # f.write(str(int(bias_3[i + 1])) + " " + str(int(bias_3[i])) + "\n")
            if i == co - 2:
                f.write(hex_str2 + hex_str1)
            else:
                f.write(hex_str2 + hex_str1 + "\n")


def weight11_to_txt(weight_path, weight):
    co, ci, _, _ = weight.shape
    with open(weight_path, 'w') as f:
        for m in range(0, co, 16):
            for k in range(0, ci, 16):
                for n in range(16):
                    s1 = 0
                    s2 = 0
                    s3 = 0
                    s4 = 0
                    s5 = 0
                    s6 = 0
                    s7 = 0
                    s8 = 0
                    for z in range(2):
                        s1 |= ((weight[m + n][k + z + 0][0][0] & 0xff) << (z * 8))
                    for z in range(2):
                        s2 |= ((weight[m + n][k + z + 2][0][0] & 0xff) << (z * 8))
                    for z in range(2):
                        s3 |= ((weight[m + n][k + z + 4][0][0] & 0xff) << (z * 8))
                    for z in range(2):
                        s4 |= ((weight[m + n][k + z + 6][0][0] & 0xff) << (z * 8))
                    for z in range(2):
                        s5 |= ((weight[m + n][k + z + 8][0][0] & 0xff) << (z * 8))
                    for z in range(2):
                        s6 |= ((weight[m + n][k + z + 10][0][0] & 0xff) << (z * 8))
                    for z in range(2):
                        s7 |= ((weight[m + n][k + z + 12][0][0] & 0xff) << (z * 8))
                    for z in range(2):
                        s8 |= ((weight[m + n][k + z + 14][0][0] & 0xff) << (z * 8))
                    hex_str1 = f"{s1:04x}"
                    hex_str2 = f"{s2:04x}"
                    hex_str3 = f"{s3:04x}"
                    hex_str4 = f"{s4:04x}"
                    hex_str5 = f"{s5:04x}"
                    hex_str6 = f"{s6:04x}"
                    hex_str7 = f"{s7:04x}"
                    hex_str8 = f"{s8:04x}"
                    # if m == co - 1 and k == ci - 1 and n == c - 16:
                    #     f.write(
                    #         hex_str8 + hex_str7 + hex_str6 + hex_str5 + hex_str4 + hex_str3 + hex_str2 + hex_str1)
                    # else:
                    f.write(hex_str8 + hex_str7 + hex_str6 + hex_str5 + hex_str4 + hex_str3 + hex_str2 + hex_str1 + "\n")
                    # f.write(
                    #     str(weight[m + n][k + 0][0][0]) + " " + str(weight[m + n][k + 1][0][0]) + " " + str(
                    #         weight[m + n][k + 2][0][0]) + " " + str(
                    #         weight[m + n][k + 3][0][0]) + " " + str(weight[m + n][k + 4][0][0]) + " " + str(
                    #         weight[m + n][k + 5][0][0]) + " " + str(
                    #         weight[m + n][k + 6][0][0]) + " " + str(weight[m + n][k + 7][0][0]) + " " + str(
                    #         weight[m + n][k + 8][0][0]) + " " + str(
                    #         weight[m + n][k + 9][0][0]) + " " + str(weight[m + n][k + 10][0][0]) + " " + str(
                    #         weight[m + n][k + 11][0][0]) + " " + str(
                    #         weight[m + n][k + 12][0][0]) + " " + str(weight[m + n][k + 13][0][0]) + " " + str(
                    #         weight[m + n][k + 14][0][0]) + " " + str(
                    #         weight[m + n][k + 15][0][0]) + "\n")


def scale_zero_to_txt(path, s1, s2, s3, z1, z3):
    with open(path, 'w') as f:
        f.write(str(int(np.round(((s1 * s2 / s3) * (2 ** 16))).astype(np.int32))) + "\n")
        f.write(str(int(z1)) + "\n")
        f.write(str(int(z3)) + "\n")


def img_to_txt(img_path, img):
    img = img[0]
    c, h, w = img.shape
    zz = 0
    with open(img_path, 'w') as f:
        for i in range(h):
            for j in range(w):
                for k in range(0, c, 16):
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
                    if i == h - 1 and j == w - 1 and k == c - 16:
                        f.write(
                            hex_str8 + hex_str7 + hex_str6 + hex_str5 + hex_str4 + hex_str3 + hex_str2 + hex_str1)
                    else:
                        f.write(
                            hex_str8 + hex_str7 + hex_str6 + hex_str5 + hex_str4 + hex_str3 + hex_str2 + hex_str1 + "\n")


def torch_to_txt(path, img):
    img = img[0]
    c, h, w = img.shape
    with open(path, "w") as f:
        for i in range(h):
            for j in range(w):
                for k in range(c):
                    if i == h - 1 and j == w - 1 and k == c - 1:
                        f.write(str(img[k][i][j]))
                    else:
                        f.write(str(img[k][i][j]) + "\n")


def conv33_param(path, img, touch_result, weight):
    img = img[0]
    touch_result = touch_result[0]
    img_c, img_h, img_w = img.shape
    touch_c, touch_h, touch_w = touch_result.shape
    co, ci, _, _ = weight.shape
    with open(path, 'w') as f:
        f.write("col_channel_num = " + str(img_c * img_w) + "\n")
        f.write("m_data_len = " + str(touch_c * touch_w) + "\n")
        f.write("col_num = " + str(img_w) + "\n")
        f.write("calc_num = " + str((ci // 16) * (co // 8)) + "\n")
        f.write("clac_cin_num = " + str(ci // 16) + "\n")
        f.write("calc_cout_num = " + str(co // 8) + "\n")
        f.write("row_num = " + str(img_h) + "\n")
        f.write("channel_in_num = " + str(ci) + "\n")
        f.write("channel_out_num = " + str(co) + "\n")
        f.write("weight_len = " + str(ci * co * 9 + co * 16) + "\n")
        f.write("weight_num = " + str((ci * co) // 16) + "\n")


def conv11_param(path, img, touch_result, weight):
    img = img[0]
    touch_result = touch_result[0]
    img_c, img_h, img_w = img.shape
    touch_c, touch_h, touch_w = touch_result.shape
    co, ci, _, _ = weight.shape
    with open(path, 'w') as f:
        f.write("col_channel_num = " + str(img_c * img_w) + "\n")
        f.write("m_data_len = " + str(touch_c * touch_w) + "\n")
        f.write("col_num = " + str(img_w) + "\n")
        f.write("calc_num = " + str((ci // 16) * (co // 16)) + "\n")
        f.write("clac_cin_num = " + str(ci // 16) + "\n")
        f.write("calc_cout_num = " + str(co // 16) + "\n")
        f.write("row_num = " + str(img_h) + "\n")
        f.write("channel_in_num = " + str(ci) + "\n")
        f.write("channel_out_num = " + str(co) + "\n")
        f.write("weight_len = " + str(ci * co + co * 8) + "\n")
        f.write("weight_num = " + str((ci * co) // (16 * 16)) + "\n")


def add_param(path, img, s0, s1, s2, z0, z1):
    img = img[0]
    img_c, img_h, img_w = img.shape

    with open(path, 'w') as f:
        f.write("col_num = " + str(img_w * img_c) + "\n")
        f.write("row_num = " + str(img_h) + "\n")
        f.write("scale_0 = " + str(int(np.round((s0 * (2 ** 16))).astype(np.int32))) + "\n")
        f.write("scale_1 = " + str(int(np.round((s1 * (2 ** 16))).astype(np.int32))) + "\n")
        f.write("scale_2 = " + str(int((np.round(((1 / s2) * (2 ** 16)))).astype(np.int32))) + "\n")
        f.write("zero_0 = " + str(z0) + "\n")
        f.write("zero_1 = " + str(z1) + "\n")


def cat_param(path, img, s0, s1, s2, z0, z1):
    img = img[0]
    img_c, img_h, img_w = img.shape

    with open(path, 'w') as f:
        f.write("col_num = " + str(img_w * img_c) + "\n")
        f.write("row_num = " + str(img_h) + "\n")
        f.write("channel_num = " + str(img_c) + "\n")
        f.write("scale_0 = " + str(int(np.round((s0 * (2 ** 15))).astype(np.int32))) + "\n")
        f.write("scale_1 = " + str(int(np.round((s1 * (2 ** 15))).astype(np.int32))) + "\n")
        f.write("scale_2 = " + str(int((np.round(((1 / s2) * (2 ** 15)))).astype(np.int32))) + "\n")
        f.write("zero_0 = " + str(z0) + "\n")
        f.write("zero_1 = " + str(z1) + "\n")


def max_param(path, img):
    img = img[0]
    img_c, img_h, img_w = img.shape

    with open(path, 'w') as f:
        f.write("col_channel_num = " + str(img_w * img_c) + "\n")
        f.write("col_num = " + str(img_w) + "\n")
        f.write("row_num = " + str(img_h) + "\n")
        f.write("channel_num = " + str(img_c) + "\n")


def up_param(path, img):
    img = img[0]
    img_c, img_h, img_w = img.shape

    with open(path, 'w') as f:
        f.write("row_num = " + str(img_h) + "\n")
        f.write("channel_num = " + str(img_c) + "\n")
        f.write("len = " + str(img_w * img_c) + "\n")

def txt2bin(txt_path, bin_path):
    data = ""
    with open(txt_path, 'r') as txt_file:
        content = txt_file.readlines()
    with open(bin_path, 'wb') as bin_file:
        for s in content:
            s = s.replace('\n', '').replace('\r', '')
            pairs = [s[i:i + 2] for i in range(0, len(s), 2)]
            # 按组进行翻转
            reversed_pairs = pairs[::-1]
            # 重新拼成一个字符串
            reversed_s = ''.join(reversed_pairs)
            reversed_s = bytes.fromhex(reversed_s)
            bin_file.write(reversed_s)
