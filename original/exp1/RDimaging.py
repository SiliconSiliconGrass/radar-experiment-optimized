import numpy as np
from cfar import *
import matplotlib.pyplot as plt
import scipy.io as io
from scipy import misc
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # 强制使用非交互式后端，禁用窗口渲染

import time
t0 = time.time()

adcData = io.loadmat('adc_data.mat')
adcData = adcData['adcData']
# adcData = np.load('adcData.mat')
num_ADCSamples = 256
num_chirps = 64
num_frame = 32

adcData_T0 = adcData[0: 8: 1, :]
# adcData_T0 = adcData[0 : 7 : 2, :]
# adcData_T1 = adcData[2 : 8 : 2, :]

data = np.zeros((1, num_chirps * num_ADCSamples * num_frame), dtype=complex)
for k in range(4):
    data += adcData_T0[2*k, :]

data_frame = np.zeros((num_chirps, num_ADCSamples, num_frame), dtype=complex)
for k in range(num_frame):
    for m in range(num_chirps):
        data_frame[m, :, k] = data[0, num_chirps * num_ADCSamples * k +
                                      m * num_ADCSamples: num_chirps * num_ADCSamples * k + (m + 1) * num_ADCSamples]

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
        TH_cfar[m, :, k] = cfar(abs(data_fft[m, :, k]))
    data_cfar = (TH_cfar < abs(data_fft)) * abs(data_fft)

    data_RD[:, :, k] = data_cfar[int(32 - num_V / 2): int(32 + num_V / 2), 128: 128 + num_R, k]
    x0, y0 = np.where(data_RD[:, :, k] == np.max(np.max(data_RD[:, :, k])))

    tmp = data_RD[x0[0], :, k].T
    tmp = tmp / (np.max(tmp) + np.finfo(float).eps)
    RT[:, k] = tmp

    tmp = data_RD[:, y0[0], k].T
    tmp = tmp / (np.max(tmp) + np.finfo(float).eps)
    VT[:, k] = tmp

# c = 3e8
# f0 = 77e9
# fs = 10e6
# Kr = 105e12
# PRT = 138e-6
# lambda_0 = c / f0
#
# r_axis = np.linspace(-fs / 2.0, fs / 2.0, num_ADCSamples) / Kr * c / 2.0
# v_axis = np.linspace(-1.0 / (2.0 * PRT), 1.0 / (2.0 * PRT), num_chirps) * lambda_0 / 2.0
#
# R_axis = r_axis[128:128 + 32 - 1]
# V_axis = v_axis[int(32 - num_V / 2): int(32 + num_V / 2)]

# fig, axs = plt.subplots(1, 2)
#
# axs[0].imshow(abs(RT), extent=[1, 32, R_axis[0], R_axis[-1]], aspect='auto', cmap='gray')
# axs[0].set_xlabel('Frames')
# axs[0].set_ylabel('Range/m')
# axs[0].set_title('RT')
#
# axs[1].imshow(abs(VT), extent=[1, 32, V_axis[0], V_axis[-1]], aspect='auto', cmap='gray')
# axs[1].set_xlabel('Frames')
# axs[1].set_ylabel('Velocity/m/s')
# axs[1].set_title('VT')
#
# plt.show()


# RT_32 = cv2.resize(abs(RT), (32, 32))
# plt.matshow(RT_32, cmap='gray')
# plt.axis('off')
# plt.show()
# RT_32 = cv2.resize(abs(RT), (32, 32))
plt.figure(figsize=(32, 32), dpi=1)
plt.imshow(abs(RT), cmap='gray')
plt.axis('off')
plt.gca().xaxis.set_major_locator(plt.NullLocator())
plt.gca().yaxis.set_major_locator(plt.NullLocator())
plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
plt.margins(0, 0)
plt.savefig('RT.jpg', transparent=True, dpi=1, pad_inches=0)

# VT_32 = cv2.resize(abs(VT), (32, 32))
plt.figure(figsize=(32, 32), dpi=1)
plt.imshow(abs(VT), cmap='gray')
plt.axis('off')
plt.gca().xaxis.set_major_locator(plt.NullLocator())
plt.gca().yaxis.set_major_locator(plt.NullLocator())
plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
plt.margins(0, 0)
plt.savefig('VT.jpg', transparent=True, dpi=1, pad_inches=0)

t1 = time.time()
print(f'Original RDimaging.py cost time: {t1 - t0:.4f} s.')