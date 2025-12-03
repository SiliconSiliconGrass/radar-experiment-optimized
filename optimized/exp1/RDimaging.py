import numpy as np
from cfar import *
import matplotlib.pyplot as plt
import scipy.io as io
from scipy import misc
import cv2
from PIL import Image
import matplotlib
import time

t0 = time.time()

def plot_RD(input_file_name: str, output_file_name_prefix: str):
    matplotlib.use('Agg')  # 强制使用非交互式后端，禁用窗口渲染
    
    adcData = io.loadmat(input_file_name)
    adcData: np.ndarray = adcData['adcData']
    # adcData = np.load('adcData.mat')
    num_ADCSamples = 256
    num_chirps = 64
    num_frame = 32

    adcData_T0 = adcData[0: 8: 1, :]
    # adcData_T0 = adcData[0 : 7 : 2, :]
    # adcData_T1 = adcData[2 : 8 : 2, :]

    data: np.ndarray = np.sum(adcData_T0[0:8:2, :], axis=0).reshape(1, -1)
    data_frame = data.reshape(num_frame, num_chirps, num_ADCSamples).transpose(1, 2, 0)

    # MTI
    num_mti = num_chirps - 2
    data_mti = np.zeros((num_mti, num_ADCSamples, num_frame), dtype=complex)
    for k in range(num_frame):
        for m in range(num_mti):
            data_mti[m, :, k] = data_frame[m, :, k] - data_frame[m + 2, :, k]

    # 二维FFT
    data_fft = np.zeros((num_mti, num_ADCSamples, num_frame), dtype=complex)
    for k in range(num_frame):
        # for m in range(num_mti):
        data_fft[:, :, k] = np.fft.fftshift(np.fft.fft2(data_mti[:, :, k]))

    # CFAR
    num_R = 32
    num_V = 32
    TH_cfar = np.zeros((num_mti, num_ADCSamples, num_frame), dtype=complex)
    data_RD = np.zeros((num_V, num_R, num_frame), dtype=complex)
    RT = np.zeros((num_R, num_frame), dtype=complex)
    VT = np.zeros((num_V, num_frame), dtype=complex)

    for k in range(num_frame):
        for m in range(num_mti):
            # TH_cfar[m, :, k] = cfar(abs(data_fft[m, :, k]))
            # TH_cfar[m, :, k] = cfar_scipy(abs(data_fft[m, :, k])) # new
            TH_cfar[m, :, k] = cfar_scipy_with_edge(abs(data_fft[m, :, k])) # new
            
        data_cfar = (TH_cfar < abs(data_fft)) * abs(data_fft)

        data_RD[:, :, k] = data_cfar[int(32 - num_V / 2): int(32 + num_V / 2), 128: 128 + num_R, k]
        x0, y0 = np.where(data_RD[:, :, k] == np.max(np.max(data_RD[:, :, k])))

        tmp = data_RD[x0[0], :, k].T
        tmp = tmp / (np.max(tmp) + np.finfo(float).eps)
        RT[:, k] = tmp

        tmp = data_RD[:, y0[0], k].T
        tmp = tmp / (np.max(tmp) + np.finfo(float).eps)
        VT[:, k] = tmp

    plt.figure(figsize=(32, 32), dpi=1)
    plt.imshow(abs(RT), cmap='gray')
    plt.axis('off')
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(output_file_name_prefix + '_RT.jpg', transparent=True, dpi=1, pad_inches=0)

    # VT_32 = cv2.resize(abs(VT), (32, 32))
    plt.figure(figsize=(32, 32), dpi=1)
    plt.imshow(abs(VT), cmap='gray')
    plt.axis('off')
    plt.gca().xaxis.set_major_locator(plt.NullLocator())
    plt.gca().yaxis.set_major_locator(plt.NullLocator())
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(output_file_name_prefix + '_VT.jpg', transparent=True, dpi=1, pad_inches=0)

    plt.close()

if __name__ == '__main__':
    t0 = time.time()
    plot_RD('adc_data_new.mat', 'test')
    t1 = time.time()
    print('RD imaging time: ', t1 - t0)
