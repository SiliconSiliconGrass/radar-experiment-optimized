import torch
from PIL import Image
from torchvision import transforms
from torch.autograd import Variable
from new_train import CNN
import glob
import time
import numpy as np
import os
import matplotlib.pyplot as plt

to_tensor = transforms.ToTensor()

labels = {'AA': 0, 'BB': 1, 'BF': 2, 'CC': 3, 'DD': 4, 'DU': 5, 'FB': 6, 'FF': 7, 'FL': 8, 'FR': 9, 'LL': 10, 'LR': 11,
          'RL': 12, 'RR': 13, 'UD': 14, 'UU': 15}

def predict(use_cuda, model, input_image_paths):
    test_images = [0, 0, 0, 0]
    assert len(input_image_paths) == 4
    for i, image_path in enumerate(input_image_paths):
        test_images[i] = Image.open(image_path)
        test_images[i] = torch.squeeze(to_tensor(test_images[i]))
    test_image_tensor = torch.stack(test_images, 0)
    # test_image_tensor = transform(test_image)

    if use_cuda:
        test_image_tensor = test_image_tensor.cuda()
    else:
        test_image_tensor = test_image_tensor
    
    # print(test_image_tensor.shape)
    test_image_tensor = test_image_tensor.mean(dim=1)  # 变成 [4, 32, 32]
    # print(test_image_tensor.shape)

    test_image_tensor = Variable(torch.unsqueeze(test_image_tensor, dim=0).float(), requires_grad=False)

    # breakpoint()

    with torch.no_grad():
        model.eval()  # 进行预测，需要以评估模式打开模型
        # print(model)
        out = model(test_image_tensor)
        ps = torch.exp(out)
        # print('No1.  ',ps)
        ps = ps / torch.sum(ps)
        # print('No2.  ',ps)
        topk, topclass = ps.topk(1, dim=1)
        # print('topk: ',topk,'   topclass: ',topclass)
        return (list(labels.keys())[topclass.cpu().numpy()[0][0]], topk.cpu().numpy()[0][0])

model_path = './weights/best_resnet.pth'
model = torch.load(model_path, weights_only=False, map_location=torch.device('cpu'))

test_dir = '../exp1/figs'

dirs = sorted(os.listdir(test_dir))

for dirname in dirs:
    image_path = os.path.join(test_dir, dirname)
    image_name = dirname

    data_types = ['FW', 'FY', 'RT', 'VT']
    # data_paths = [os.path.join(image_path, data_path) for data_path in data_paths]
    input_image_paths = [os.path.join(image_path, f'{image_name}_{data_type}.jpg') for data_type in data_types]
    result = predict(use_cuda = False, model = model, input_image_paths = input_image_paths)

    print(f'{image_name}: {result[0]} with {result[1]:.4f} confidence')
