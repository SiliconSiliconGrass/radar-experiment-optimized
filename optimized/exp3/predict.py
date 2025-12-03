import torch
from PIL import Image
from torchvision import transforms
from torch.autograd import Variable
import glob
import time
import numpy as np
import os
import matplotlib.pyplot as plt
from new_train import CNN
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# --------------------------------------------------------------------
# 该脚本用来进行未知样本的预测，由于预测和测试数据统计功能相似所以写一块了
# predict函数用于单样本检测
# predict_fold用于整个文件夹下样本的检测
# test用来测试，进行统计
# --------------------------------------------------------------------
to_tensor = transforms.ToTensor()
# labels写成字典同样多余。。

def predict(use_cuda, model, image_path, image_name, data_paths):
    test_images = [0, 0, 0, 0]
    for i in range(4):
        test_images[i] = Image.open(image_path + '/' + data_paths[i] + '/' + image_name + data_paths[i] + '.jpg')
        test_images[i] = torch.squeeze(to_tensor(test_images[i]))
    test_image_tensor = torch.stack(test_images, 0)
    # test_image_tensor = transform(test_image)

    if use_cuda:
        test_image_tensor = test_image_tensor.cuda()
    else:
        test_image_tensor = test_image_tensor
    test_image_tensor = Variable(torch.unsqueeze(test_image_tensor, dim=0).float(), requires_grad=False)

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


def predict_fold(use_cuda, model, image_path, data_paths):
    filePath = image_path + '/' + data_paths[0] + '/'
    name_list = os.listdir(filePath)
    for name in name_list:
        name = name[:-9]
        test_images = [0, 0, 0, 0]
        for i in range(4):
            test_images[i] = Image.open(image_path + '/' + data_paths[i] + '/' + name + data_paths[i] + '.jpg')
            test_images[i] = torch.squeeze(to_tensor(test_images[i]))
        test_image_tensor = torch.stack(test_images, 0)
        # test_image_tensor = transform(test_image)

        if use_cuda:
            test_image_tensor = test_image_tensor.cuda()
        else:
            test_image_tensor = test_image_tensor
        test_image_tensor = Variable(torch.unsqueeze(test_image_tensor, dim=0).float(), requires_grad=False)

        with torch.no_grad():
            model.eval()
            # print(model)
            out = model(test_image_tensor)
            ps = torch.exp(out)
            # print('No1.  ',ps)
            ps = ps / torch.sum(ps)
            # print('No2.  ',ps)
            topk, topclass = ps.topk(1, dim=1)
            # print('topk: ',topk,'   topclass: ',topclass)

            label = list(labels.keys())[topclass.cpu().numpy()[0][0]]
            score = topk.cpu().numpy()[0][0]
            print(' The class of the sample named <', name, '> belongs to ', label, '.', 'The probability is ', score,
                  '.')


def test(use_cuda, model, test_img_path, labels, data_paths):
    statstic = []
    for label in list(labels.keys()):
        filePath = test_img_path + '/' + label + '/' + data_paths[0] + '/'
        name_list = os.listdir(filePath)
        sample_num = len(name_list)
        correct_num = 0
        for name in name_list:
            name = name[:-9]
            test_images = [0, 0, 0, 0]
            for i in range(4):
                test_images[i] = Image.open(test_img_path + '/' + label + '/' + data_paths[i] + '/' + name + data_paths[i] + '.jpg').convert('L')
                test_images[i] = torch.squeeze(to_tensor(test_images[i]))  # <-- 问题点
            test_image_tensor = torch.stack(test_images, 0)

            if use_cuda:
                test_image_tensor = test_image_tensor.cuda()
            else:
                test_image_tensor = test_image_tensor
            test_image_tensor = Variable(torch.unsqueeze(test_image_tensor, dim=0).float(), requires_grad=False)

            with torch.no_grad():
                model.eval()
                # print(model)
                out = model(test_image_tensor)
                ps = torch.exp(out)
                # print('No1.  ',ps)
                ps = ps / torch.sum(ps)
                # print('No2.  ',ps)
                topk, topclass = ps.topk(1, dim=1)
                # print('topk: ',topk,'   topclass: ',topclass)
                lab = list(labels.keys())[topclass.cpu().numpy()[0][0]]
                if lab == label:
                    correct_num += 1
        statstic.append((correct_num) * 1.0 / (sample_num * 1.0))
    statstic.append(sum(statstic) / len(statstic))
    type_names = list(labels.keys())
    type_names.append('all')
    print(type_names)
    print(statstic)
    '''for i in range(len(type_names)):
        type_names[i]=str(type_names[i])'''

    # -----------------------下面为画统计图-----------------------
    plt.figure(figsize=(9, 5))
    plt.bar(type_names, statstic, width=0.6, align='center')
    plt.title('The ACC of the Test Set')
    plt.xlabel('types')
    plt.ylabel('test acc')
    for x, y in enumerate(statstic):
        plt.text(x, y, '%s' % round(y, 2), ha='center', va='bottom')
    # plt.legend(labels=['Audubon', 'MSY'])
    plt.tight_layout()
    plt.savefig('./result/our2_acc_fig.jpg')

    # score=topk.cpu().numpy()[0][0]
    # print(' The class of the sample named <',name,'> belongs to ',label,'.','The probability is ',score,'.')


if __name__ == '__main__':

    labels = {'AA': 0, 'BB': 1, 'BF': 2, 'CC': 3, 'DD': 4, 'DU': 5, 'FB': 6, 'FF': 7, 'FL': 8, 'FR': 9, 'LL': 10, 'LR': 11,
          'RL': 12, 'RR': 13, 'UD': 14, 'UU': 15}
    # labels = {'DD': 0, 'LL': 1, 'RR': 2, 'UU': 3}
    data_paths = ['AT_FW', 'AT_FY', 'RT', 'VT']
    model_path = './weights/best_resnet.pth'  # 模型路径
    # model_path = './weights/resnet_epoch20.pkl'
    img_path = './predict'  # 用于预测的文件路径，下面包含四种图像路径
    # img_path='./data/val/UU'
    test_img_path = './data/test'  # 用于测试统计的图像路径，包含16种标签和4种图像路径
    mode = 'test'  # 脚本模式single-单样本   folder-多样本    test-测试统计
    model = torch.load(model_path,weights_only=False)
    use_cuda = True if torch.cuda.is_available else False
    if use_cuda:
        model.cuda()
    # start = time.time()
    if mode == 'single':
        # 单样本在此写出文件名，不包含后缀，比如AA_81样本，包含AA_81AT_FW，AA_81_AT_FY。。。四个文件，写AA_81即可
        label, score = predict(1, model, img_path, 'AA_81', data_paths)
        print(' The class of the sample is ', label, '.', '\n', 'The probability that the sample belongs to ', label,
              ' class is ', score, '.', '\n')
    elif mode == 'folder':
        predict_fold(1, model, img_path, data_paths)
    elif mode == 'test':
        test(use_cuda, model, test_img_path, labels, data_paths)
    # end = time.time()
    # print('time consume: {}'.format(end - start))
