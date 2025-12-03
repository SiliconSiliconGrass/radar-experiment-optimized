import numpy as np
from PIL import Image
import glob
from torch.utils.data.dataset import Dataset
import torch
from torchvision import transforms


# ----------------------------------------------------------------------------
# 该脚本用于加载样本为四张图像堆叠成尺寸为32*32，通道数为4的张量
# 该脚本默认了数据集放在了该脚本目录中的data文件夹下的train val test 文件夹中
# 使用pytorch进行自己独特的数据加载，需要进行重载
# 下面注释掉的代码为测试代码，没有用，方便调试而已
# ----------------------------------------------------------------------------
class RadarDataset(Dataset):
    # ------------------------------------------------------------------------
    # 以下重载三个函数的操作是必须的
    # 由于数据集有16个标签文件夹，4个图像类别文件夹，因此需要这两类路径文件夹的名称
    # mode为'train''val'或'test'，虽然后面舍弃了test
    # labels为AA,AB...名称字典，data_paths为四类图像文件的的名称列表
    # _init_函数中，只需要得到数据的路径即可，不需要打开并加载
    # ------------------------------------------------------------------------
    def __init__(self, mode, labels, data_paths):
        super(RadarDataset, self).__init__()
        self.labels = labels
        self.data_paths = data_paths  # 输入的路径有4个
        self.mode = mode
        # ar0-3用来储存一个类别中，所有四种图像的路径，对应存在ar0-3中
        # 由于不知道怎么在这个函数里边声明列表的列表或列表的数组，所以只好枚举出来了。。。。
        ar0 = list()
        ar1 = list()
        ar2 = list()
        ar3 = list()
        for i in range(len(labels)):
            for j in range(4):
                if j == 0:
                    ar0 = ar0 + glob.glob(
                        './data/' + mode + '/' + list(labels.keys())[i] + '/' + self.data_paths[j] + '/*.jpg')
                if j == 1:
                    ar1 = ar1 + glob.glob(
                        './data/' + mode + '/' + list(labels.keys())[i] + '/' + self.data_paths[j] + '/*.jpg')
                if j == 2:
                    ar2 = ar2 + glob.glob(
                        './data/' + mode + '/' + list(labels.keys())[i] + '/' + self.data_paths[j] + '/*.jpg')
                if j == 3:
                    ar3 = ar3 + glob.glob(
                        './data/' + mode + '/' + list(labels.keys())[i] + '/' + self.data_paths[j] + '/*.jpg')
                # self.images[j] = self.images[j]+ar    #单个组的图像包含多个图像，因此用glob返回一组图像的路径列表
        # 下面是为了使路径符号同意，方便进行字符串操作
        for k in range(len(ar0)):
            ar0[k] = ar0[k].replace('\\', '/')
            ar1[k] = ar1[k].replace('\\', '/')
            ar2[k] = ar2[k].replace('\\', '/')
            ar3[k] = ar3[k].replace('\\', '/')
        images = [ar0, ar1, ar2, ar3]  # 将图像路径列表结成组，方便查找
        self.images = images  # 使数组成为该类的参数，方便下边调用
        # print(self.images)
        self.length = len(self.images[0])  # 样本的长度同任意一组输入图像的数量相同
        # print(self.length)

    # _len_函数用来确定读取数据总量
    def __len__(self):
        return self.length

    # 该函数用来根据序号读取输入数据，这个操作有电脑操作，只需要根据输入序号index给出对应位置的数据即可
    def __getitem__(self, index):
        img_paths = self.images  # 上边的图像路径列表的数组
        labels = self.labels
        for i in range(4):
            img_paths[i] = self.images[i]
        img0 = Image.open(img_paths[0][index])  # 第index个样本由4组对应index位置图像组成
        img1 = Image.open(img_paths[1][index])  # 这么做同样是因为不知道怎么声明，元素为图片的列表的列表（悲
        img2 = Image.open(img_paths[2][index])
        img3 = Image.open(img_paths[3][index])
        # imgs=[img0,img1,img2,img3]
        # imgs=[img_paths[0][index],img_paths[1][index],img_paths[2][index],img_paths[3][index]]
        label = img_paths[0][index].split('/')[-3]  # 由于我们的数据时label/AT_FW/*.jpg组成，因此标签是按'/'划分，导数第三个字符串
        label = int(labels[label])  # label为标签对应序号0-15

        # print(imgs)
        # print("label: ", label,'  ',list(labels.keys())[label-1])
        # img0 = np.array(img0)
        # img1 = np.array(img1)
        # img2 = np.array(img2)
        # img3 = np.array(img3)

        # 下面这个操作比较神奇，transforms.ToTensor()不能直接用，只能委托出去用
        # to_tensor用来吧图像矩阵转化为归一化的张量
        # 一张灰度图像就是一个矩阵，也就是二维的，使用to_tensor会变成深度为1的三维张量
        # squeeze去除了三维张量中维数为1的维度
        # stack将4个图像张量堆叠，这里操作0，是是4张图像的排列按神经网络输入通道数排列，即变成4*32*32
        to_tensor = transforms.ToTensor()
        input0 = torch.squeeze(to_tensor(img0))
        input1 = torch.squeeze(to_tensor(img1))
        input2 = torch.squeeze(to_tensor(img2))
        input3 = torch.squeeze(to_tensor(img3))
        input = torch.stack([input0, input1, input2, input3], 0)
        # input=torch.stack([input,input2],0)
        # input=torch.stack([input,input3],0)
        # print (input)
        # print(input.shape)

        # 返回四通道张量及其对用标签
        return input, label

# labels={'AA':0,'BB':1,'BF':2,'CC':3,'DD':4,'DU':5,'FB':6,'FF':7,'FL':8,'FR':9,'LL':10,'LR':11,'RL':12,'RR':13,'UD':14,'UU':15}
# data_paths=['AT_FW','AT_FY','RT','VT']
# dataloader=RadarDataset("train",labels,data_paths)
# imgs,label=dataloader.__getitem__(101)
