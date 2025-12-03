from torchvision import models, transforms
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.autograd import Variable
from torch.utils.data import DataLoader
import argparse
# from dataset import MyDataSet
from model import Resnet
import time
import os
import numpy as np
from dataloader import RadarDataset
import matplotlib.pyplot as plt


def train_model(model, data_sizes, num_epochs, scheduler, dataloaders, criterion, optimizer, ):
    device1 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    since = time.time()
    use_gpu = torch.cuda.is_available()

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

                # print(labels)
                # print(inputs, labels)

                if use_gpu:
                    inputs = Variable(inputs.cuda())
                    labels = Variable(labels.cuda())
                    # inputs = inputs.cuda()
                    # labels = labels.cuda()
                    # labels = Variable(torch.from_numpy(np.array(labels)).long()).cuda()
                else:
                    inputs, labels = Variable(inputs), Variable(labels)
                optimizer.zero_grad()
                outputs = model(inputs)
                out = torch.argmax(outputs.data, 1)
                # print(torch.argmax(outputs.data, 1))
                _, preds = torch.max(outputs.data, 1)

                # print('labels:', labels)
                # print('preds:', preds)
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

    return (model, batch_train_loss_list, batch_train_acc_list, batch_num, epoch_train_loss_list, epoch_train_acc_list,
            epoch_val_loss_list, epoch_val_acc_list, epoch_num)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--model_path", default='weights', type=str)
    parser.add_argument('--num_classes', default=16, type=int)
    parser.add_argument('--lr', default=0.0000001, type=float)
    parser.add_argument('--momentum', default=0.5, type=float)
    parser.add_argument('--num_epochs', default=20, type=int)
    parser.add_argument('--step_size', default=105, type=int)
    args = parser.parse_args()

    use_gpu = torch.cuda.is_available()

    batch_size = args.batch_size
    num_classes = args.num_classes
    model_path = args.model_path
    if not os.path.exists(model_path):
        os.mkdir(model_path)
    num_epochs = args.num_epochs
    # 在这里不需要把标签按字典的形式排出，用列表即可，这里因为按照参考的脚本改的，就按之前的逻辑了，，但是多余
    labels = {'AA': 0, 'BB': 1, 'BF': 2, 'CC': 3, 'DD': 4, 'DU': 5, 'FB': 6, 'FF': 7, 'FL': 8, 'FR': 9, 'LL': 10,
              'LR': 11, 'RL': 12, 'RR': 13, 'UD': 14, 'UU': 15}
    data_paths = ['AT_FW', 'AT_FY', 'RT', 'VT']
    # dataloader=RadarDataset("train",labels,data_paths)
    # load train/val dataset
    # image_datasets = {x:RadarDataset("train",labels,data_paths) for x in ['train', 'val']}

    # 下面是数据加载器。按字典的形式写出，没啥用，语义明显而已，shuffle用于随机加载数据
    dataloaders = dict()
    radar_train_set = RadarDataset("train", labels, data_paths)
    radar_val_set = RadarDataset("val", labels, data_paths)
    dataloaders['train'] = DataLoader(
        radar_train_set,
        batch_size=batch_size,
        shuffle=True
    )
    dataloaders['val'] = DataLoader(
        radar_val_set,
        batch_size=batch_size,
        shuffle=True
    )
    # dataloaders = {x:DataLoader(
    #     image_datasets[x],
    #     batch_size=batch_size,
    #     shuffle=True
    # ) for x in ['train', 'val']
    # }
    # data_sizes = {x:len(image_datasets[x]) for x in ['train', 'val']}

    # 下面用来获取数据集和验证集的数据量
    data_sizes = dict()
    data_sizes['train'] = radar_train_set.__len__()
    data_sizes['val'] = radar_val_set.__len__()
    # print(len(dataloaders['train']))

    model = Resnet.ResNet18()
    if use_gpu:
        model.cuda()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.005, momentum=0.9)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.2)
    (model, batch_train_loss_list, batch_train_acc_list, batch_num,
     epoch_train_loss_list, epoch_train_acc_list,
     epoch_val_loss_list, epoch_val_acc_list,
     epoch_num) = train_model(model=model,
                              data_sizes=data_sizes,
                              dataloaders=dataloaders,
                              num_epochs=num_epochs,
                              scheduler=exp_lr_scheduler,
                              criterion=criterion,
                              optimizer=optimizer)

    torch.save(model, os.path.join(model_path, 'best_resnet.pth'))

    # --------------------------下面用来画图------------------------
    fig, ax = plt.subplots()
    ax.plot(batch_num, batch_train_loss_list, label='batch loss')
    ax.plot(batch_num, batch_train_acc_list, label='batch acc')
    ax.set_xlabel('batch nums')
    ax.set_ylabel('value')
    ax.set_title('The Values in the Training per Batch')
    ax.legend()
    fig.savefig('./result/batch_fig.jpg')

    fig1, ax1 = plt.subplots()
    ax1.plot(epoch_num, epoch_train_loss_list, label='train loss')
    ax1.plot(epoch_num, epoch_val_loss_list, label='val loss')
    ax1.set_xlabel('epoch nums')
    ax1.set_ylabel('loss')
    ax1.set_ylim(0, 0.2, 0.01)
    ax1.set_title('The Loss per Epoch')
    ax1.legend()
    fig1.savefig('./result/epoch_loss_fig.jpg')

    fig2, ax2 = plt.subplots()
    ax2.plot(epoch_num, epoch_train_acc_list, label='train acc')
    ax2.plot(epoch_num, epoch_val_acc_list, label='val acc')
    ax2.set_xlabel('epoch nums')
    ax2.set_ylabel('acc')
    ax2.set_title('The Acc per Epoch')
    ax2.legend()
    fig2.savefig('./result/epoch_acc_fig.jpg')
