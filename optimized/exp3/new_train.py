import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.autograd import Variable
from matplotlib import pyplot as plt
import torch.nn.functional as F
import glob
from torch.utils.data.dataset import Dataset
from PIL import Image
import argparse
import os
import torch.optim as optim
from torch.optim import lr_scheduler
# from train import *
import time
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

class ResidualBlock(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):#__init()中必须自己定义可学习的参数
        super(ResidualBlock, self).__init__()  #调用nn.Module的构造函数
        # 左边支路指残差块中按顺序执行的普通卷积网络
        self.left = nn.Sequential(
            # 注意此处可能步长会改变
            nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outchannel),#最常用于卷积网络中(防止梯度消失或爆炸)
            nn.ReLU(inplace=True),#implace=True是把输出直接覆盖到输入中，节省内存
            nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(outchannel)
        )
        # 右边支路
        self.shortcut = nn.Sequential()
        # 若右边支路进行了尺度降stride倍，则这边运用卷积层，用同样步长降，再加一个BN层
        if stride != 1 or inchannel != outchannel:
            #只有步长为1并且输入通道和输出通道相等特征图大小才会一样，如果不一样，需要在合并之前进行统一
            self.shortcut = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outchannel)
            )

    def forward(self, x):#实现前向传播过程
        out = self.left(x)#先执行普通卷积神经网络
        out += self.shortcut(x)#再加上原始x数据
        # 最后加一个relu激活函数
        out = F.relu(out)
        return out

# 示例网络1
class ResNet(nn.Module):
    def __init__(self, ResidualBlock, num_classes=16):  # 咱们有16类
        super(ResNet, self).__init__()
        self.inchannel = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1, bias=False),  # 这个的第一个参数为输入通道数，咱们的是4，
            nn.BatchNorm2d(64),  # 设置参数为卷积的输出通道数
            nn.ReLU(),
        )
        # 一个残差单元，每个单元中包含2个残差块
        self.layer1 = self.make_layer(ResidualBlock, 64, 2, stride=1)
        self.layer2 = self.make_layer(ResidualBlock, 128, 2, stride=2)
        self.layer3 = self.make_layer(ResidualBlock, 256, 2, stride=2)
        self.layer4 = self.make_layer(ResidualBlock, 512, 2, stride=2)
        self.fc = nn.Linear(512, num_classes)  # 全连接层(1,512)-->(1,10)

    def make_layer(self, block, channels, num_blocks, stride):
        # 该计算为列表组合
        # 将该单元中所有残差块的步数做成一个一个向量，
        # 第一个残差块的步数由传入参数指定，
        # 后边num_blocks-1个残差块的步数全部为1，
        # 第一个单元为[1,1]，后边三个单元为[2,1]
        strides = [stride] + [1] * (num_blocks - 1)  # strides=[1,1]或[2,1]
        layers = []
        for stride in strides:
            # class ResidualBlock(nn.Module):
            #     def __init__(self, inchannel, outchannel, stride=1):
            layers.append(block(self.inchannel, channels, stride))
            # 执行每一个残差块，定义向量存储每个残差块的输出值
            self.inchannel = channels
        # 如果*加在了实参上，代表的是将向量拆成一个一个的元素
        # 列表变量前面加*号为去列表变量传输，此处返回两个叠成的layers
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)  # 平均池化，4*4的局部特征取平均值，最后为(512,1,1)
        out = out.view(out.size(0), -1)  # 转换为(1,512)的格式
        out = self.fc(out)
        return out

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3),  # 4, 30 ,30
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True))

        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3),  # 32, 28, 28
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2))  # 32, 14,14

        self.layer3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3),  # 64,12,12
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True))

        self.layer4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3),  # 128,10,10
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2))  # 128, 5,5

        self.fc = nn.Sequential(
            nn.Linear(3200, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 16))

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x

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


def train_model(model, num_epochs, scheduler, criterion, optimizer,labels):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    since = time.time()

    """定义一些需要保存的训练变量"""
    best_model_wts = model.state_dict()
    best_acc = 0.0
    batch_train_loss_list = []  # 存放训练过程中每单位批次的误差
    batch_train_acc_list = []  # 存放训练过程中每单位批次的准确率
    batch_num = []  # 训练过程的单位批次序数列表
    epoch_train_loss_list = []  # 存放训练过程中每一轮次的误差
    epoch_train_acc_list = []  # 存放训练过程中每一轮次的准确率
    epoch_num = []  # 训练过程的轮次序数列表
    epoch_val_loss_list = []  # 存放每一轮之后验证的误差
    epoch_val_acc_list = []  # 存放每一轮之后验证的准确率

    """定义训练标签，load数据"""
    # labels = {'AA': 0, 'BB': 1, 'BF': 2, 'CC': 3, 'DD': 4, 'DU': 5, 'FB': 6, 'FF': 7, 'FL': 8, 'FR': 9, 'LL': 10,
    #           'LR': 11, 'RL': 12, 'RR': 13, 'UD': 14, 'UU': 15}
    # labels = {'DD': 0, 'LL': 1, 'RR': 2, 'UU': 3}
    data_paths = ['AT_FW', 'AT_FY', 'RT', 'VT']
    dataloaders = dict()
    radar_train_set = RadarDataset("train", labels, data_paths)
    radar_val_set = RadarDataset("val", labels, data_paths)
    dataloaders['train'] = DataLoader(radar_train_set, batch_size=batch_size, shuffle=True)
    dataloaders['val'] = DataLoader(radar_val_set, batch_size=batch_size, shuffle=True)

    """获取训练集和验证集的数据量"""
    data_sizes = dict()
    data_sizes['train'] = radar_train_set.__len__()
    data_sizes['val'] = radar_val_set.__len__()

    """开始训练"""
    for epoch in range(num_epochs):
        begin_time = time.time()
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 40)

        for phase in ['train', 'val']:
            count_batch = 0
            if phase == 'train':
                scheduler.step()
                model.train(True)
            else:
                model.train(False)
            running_loss = 0.0
            running_corrects = 0.0
            for i, data in enumerate(dataloaders[phase]):
                count_batch += 1

                inputs, labels = data
                inputs = Variable(inputs).to(device)
                labels = Variable(labels).to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                out = torch.argmax(outputs.data, 1)
                _, preds = torch.max(outputs.data, 1)
                loss = criterion(outputs, labels)
                if phase == 'train':
                    loss.backward()
                    optimizer.step()
                running_loss += loss.data
                running_corrects += torch.sum(preds == labels.data).to(torch.float32)

                if count_batch % 10 == 0:
                    # print('batch_size * count_batch:', batch_size * count_batch)
                    batch_loss = running_loss / (batch_size * count_batch)
                    batch_acc = running_corrects / (batch_size * count_batch)
                    batch_train_loss_list.append(batch_loss)  # 记录批次效果
                    batch_train_acc_list.append(batch_acc)
                    batch_num.append(len(batch_num) + 1)
                    print('{} Epoch [{}] Batch Loss: {:.4f} Acc:{:.4f} Time: {:.4f}s'.format(
                        phase, epoch, batch_loss, batch_acc, time.time() - begin_time
                    ))
                    begin_time = time.time()
            # 到了这个位置说明已经完成一轮训练，所以下面紧接着的是记录训练效果
            epoch_loss = running_loss / (batch_size * count_batch)
            epoch_acc = running_corrects / (batch_size * count_batch)
            if phase == 'train':
                epoch_train_loss_list.append(epoch_loss)
                epoch_train_acc_list.append(epoch_acc)
        # 到这里说明验证完了，记录验证效果
        epoch_loss = running_loss / data_sizes[phase]
        epoch_acc = running_corrects / data_sizes[phase]
        epoch_val_loss_list.append(epoch_loss)
        epoch_val_acc_list.append(epoch_acc)
        print('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))
        epoch_num.append(len(epoch_num) + 1)

        if phase == 'train':
            if not os.path.exists(model_path):
                os.mkdir(model_path)
            torch.save(model, os.path.join(model_path, 'resnet_epoch{}.pkl').format(epoch))
        # torch.save(model, os.path.join(model_path, 'resnet_epoch{}.pkl').format(epoch))

        if phase == 'val' and epoch_acc > best_acc:
            best_acc = epoch_acc
            best_model_wts = model.state_dict()

        time_elapsed = time.time() - since
        print('Training completed in {:.0f}mins {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
        print('Best val Acc: {:.4f}'.format(best_acc))

        model.load_state_dict(best_model_wts)

    return (epoch_train_loss_list, epoch_val_acc_list, epoch_num)

if __name__ == '__main__':

    labels = {'AA': 0, 'BB': 1, 'BF': 2, 'CC': 3, 'DD': 4, 'DU': 5, 'FB': 6, 'FF': 7, 'FL': 8, 'FR': 9, 'LL': 10,
            'LR': 11, 'RL': 12, 'RR': 13, 'UD': 14, 'UU': 15}
    # labels = {'DD': 0, 'LL': 1, 'RR': 2, 'UU': 3}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # use_gpu = torch.cuda.is_available()
    batch_size = 32
    num_classes = 16  # 多少种手势
    num_epochs = 5
    model_path = 'weights'
    if not os.path.exists(model_path):
        os.mkdir(model_path)

    # model = ResNet(ResidualBlock).to(device)
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.005, momentum=0.9)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.2)

    """开始训练"""
    (epoch_train_loss_list, epoch_val_acc_list, epoch_num) = train_model(model=model,
                              num_epochs=num_epochs,
                              scheduler=exp_lr_scheduler,
                              criterion=criterion,
                              optimizer=optimizer,
                              labels=labels)
    plt.figure()
    x = range(0, num_epochs)
    plt.plot(x, torch.tensor(epoch_train_loss_list, device='cpu'))
    plt.title('Train Loss-EPOCH')
    plt.xlabel('EPOCH(SGD, lr=0.01)')
    plt.ylabel('Train Loss')
    plt.show()
    plt.tight_layout()
    plt.savefig('./result/Train Loss-EPOCH.jpg')

    plt.figure()
    plt.plot(x, torch.tensor(epoch_val_acc_list, device='cpu'))
    plt.title('Test Accuracy-Epoch')
    plt.xlabel('EPOCH(SGD, lr=0.01)')
    plt.ylabel('Accuracy')
    plt.show()
    torch.save(model, os.path.join(model_path, 'best_resnet.pth'))
    plt.tight_layout()
    plt.savefig('./result/Test Accuracy-Epoch.jpg')
