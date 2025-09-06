import torch
import numpy as np

model_path = 'model_data/yolov5n_quant.pth'
device = 'cpu'
pretrained_dict = torch.load(model_path, map_location=device)

def toNpy():
    for k, v in pretrained_dict.items():
        if not ('NoneType' in str(type(v))):
            if 'weight' in k:
                np.save('./npy/' + k + '.scale', v.q_scale())
                print(v.q_scale())
                np.save('./npy/' + k + '.zero_point', v.q_zero_point())

                np.save('./npy/' + k + '.int', v.int_repr())
                # v11 = v.int_repr().numpy()
                np.save('./npy/' + k, v.dequantize().numpy())
            elif 'bias' in k:
                np.save('./npy/' + k, v.detach().numpy())
            elif 'zero_point' in k:
                np.save('./npy/' + k, v.detach().numpy())
            elif 'scale' in k:
                np.save('./npy/' + k, v.detach().numpy())
                print(v.detach().numpy())
                # print(v.detach().numpy())


toNpy()

