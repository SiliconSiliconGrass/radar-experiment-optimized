import numpy as np
import scipy.io as io
import matplotlib.pyplot as plt
# from scipy import misc
# from cv2 import imresize
import cv2
import matplotlib
import time
import numba
matplotlib.use('Agg')  # 强制使用非交互式后端，禁用窗口渲染

@numba.jit(nopython=True)
def get_music_spectrum(adcData: np.ndarray):
    c = 3e8
    f0 = 77e9
    lamda = c / f0

    num_ADCSamples = 256
    num_chirps = 64
    num_frame = 32
    num_RX = 8

    # 先重组整个数组结构
    data = adcData.reshape(num_RX, num_frame, num_chirps, num_ADCSamples)
    # 调整维度顺序
    data = data.transpose(0, 3, 2, 1)

    # MTI
    interval = 3
    num_MTI = num_chirps - interval  # 双脉冲对消间隔2
    data_MTI = data[:, :, :-interval, :] - data[:, :, interval:, :]

    d_base = 0.5 * lamda  # 基线长度

    # 方位角
    d = np.arange(0, 3 * d_base, d_base)
    space_num = 101
    angle = np.linspace(-50, 50, space_num)  # 用于存放幅度-角度曲线横轴
    Pmusic1 = np.zeros(space_num)  # 用于存放幅度-角度曲线
    Pmusic2 = np.zeros(space_num)  # 用于存放幅度-角度曲线
    Pmusic_mn = np.zeros((space_num, num_frame * num_MTI))  # 用于存放AT图

    index = 0  # 脉冲计数
    for ii in range(num_frame):  # 遍历32帧，分别求取每帧中间一个PRT的AT图
        for jj in range(num_MTI):
            Rxx = data_MTI[2:7:2, :, jj, ii] @ data_MTI[2:7:2, :, jj, ii].conj().T / num_ADCSamples  # 特征值分解
            D, EV = np.linalg.eig(Rxx)  # 特征值分解
            I = D.argsort()  # 将特征值排序从小到大
            EV = np.fliplr(EV[:, I])  # 对应特征矢量排序

            # 遍历每个角度，计算空间谱
            for iang in range(space_num):
                phim = np.deg2rad(angle[iang])
                a = np.exp(-1j * 2 * np.pi * d / lamda * np.sin(phim))
                En = EV[:, 1:]  # 取矩阵的第M+1到N列组成噪声子空间
                Pmusic1[iang] = 1 / np.abs(a.conj().T @ (En @ En.conj().T) @ a)

            Rxx = data_MTI[3:8:2, :, jj, ii] @ data_MTI[3:8:2, :, jj, ii].conj().T / num_ADCSamples  # 特征值分解
            D, EV = np.linalg.eig(Rxx)  # 特征值分解
            I = D.argsort()  # 将特征值排序从小到大
            EV = np.fliplr(EV[:, I])  # 对应特征矢量排序

            # 遍历每个角度，计算空间谱
            for iang in range(space_num):
                phim = np.deg2rad(angle[iang])
                a = np.exp(-1j * 2 * np.pi * d / lamda * np.sin(phim))
                En = EV[:, 1:]  # 取矩阵的第M+1到N列组成噪声子空间
                Pmusic2[iang] = 1 / np.abs(a.conj().T @ (En @ En.conj().T) @ a)
            index = index + 1
            Pmusic_abs = np.abs(Pmusic1 + Pmusic2)
            Pmmax = max(Pmusic_abs)
            Pmusic_mn[:, index-1] = ((Pmusic_abs / Pmmax)) # 归一化处理

    Pmusic_mn1 = Pmusic_mn.copy()



    # AT_FW = misc.imresize(Pmusic_mn, [32, 32])

    # 俯仰角
    d = np.arange(0, 4 * d_base, d_base)
    space_num = 91
    angle = np.linspace(-45, 45, space_num)  # 用于存放幅度-角度曲线横轴
    Pmusic = np.zeros(space_num)  # 用于存放幅度-角度曲线
    Pmusic_mmn = np.zeros((space_num, num_frame * num_MTI))  # 用于存放AT图

    index = 0  # 脉冲计数
    for ii in range(num_frame):  # 遍历32帧，分别求取每帧中间一个PRT的AT图
        for jj in range(num_MTI):
            Rxx = data_MTI[0:4, :, jj, ii] @ data_MTI[0:4, :, jj, ii].conj().T / num_ADCSamples  # 特征值分解
            D, EV = np.linalg.eig(Rxx)  # 特征值分解
            I = D.argsort()  # 将特征值排序从小到大
            EV = np.fliplr(EV[:, I])  # 对应特征矢量排序

            # 遍历每个角度，计算空间谱
            for iang in range(space_num):
                phim = np.deg2rad(angle[iang])
                a = np.exp(-1j * 2 * np.pi * d / lamda * np.sin(phim))
                En = EV[:, 1:]  # 取矩阵的第M+1到N列组成噪声子空间
                Pmusic[iang] = 1 / np.abs(a.conj().T @ (En @ En.conj().T) @ a)


            index = index + 1
            Pmusic_abs = np.abs(Pmusic)
            Pmmax = max(Pmusic_abs)
            Pmusic_mmn[:, index-1] = ((Pmusic_abs / Pmmax)) # 归一化处理

    return Pmusic_mn, Pmusic_mmn


def plot_AT(input_file_name, output_file_name_prefix):
    adcData = io.loadmat(input_file_name)
    adcData: np.ndarray = adcData['adcData']
    Pmusic_mn, Pmusic_mmn = get_music_spectrum(adcData)

    fig, axs = plt.subplots(1, 2)
    
    axs[0].imshow(np.abs(Pmusic_mn), aspect='auto', cmap='gray')
    axs[0].set_xlabel('Frames')
    axs[0].set_ylabel('Angle')
    axs[0].set_title('AT_FW')

    axs[1].imshow(np.abs(Pmusic_mmn), aspect='auto', cmap='gray')
    axs[1].set_xlabel('Frames')
    axs[1].set_ylabel('Angle')
    axs[1].set_title('AT_FY')

    AT_FW = cv2.resize(np.abs(Pmusic_mn), (32, 32))
    plt.figure(figsize=(32, 32), dpi=1)
    plt.imshow(AT_FW, cmap='gray')
    plt.axis('off')
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(output_file_name_prefix + '_FW.jpg', transparent=True, dpi=1, pad_inches=0)
    
    AT_FY = cv2.resize(np.abs(Pmusic_mmn), (32, 32))
    plt.figure(figsize=(32, 32), dpi=1)
    plt.imshow(AT_FY, cmap='gray')
    plt.axis('off')
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(output_file_name_prefix + '_FY.jpg', transparent=True, dpi=1, pad_inches=0)
    
    plt.close()
    

if __name__ == '__main__':
    for i in range(10):
        t0 = time.time()
        plot_AT('adcData.mat', 'test')
        t1 = time.time()
        print('AT imaging time: ', t1 - t0)
    