import numpy as np
import scipy.io as sio
import time

def bin2mat(input_file: str, output_file: str, num_RX: int = 4, num_ADCSamples: int = 256):
    '''
    将雷达原始数据bin文件转换为mat文件

    Args:
        input_file:      bin文件路径
        output_file:     mat文件路径
        num_RX:          雷达天线数
        num_ADCSamples:  每个采样点的ADC样本数
    '''

    with open(input_file, 'rb') as f:
        adcData = np.fromfile(f, dtype=np.int16)

    filesize = adcData.size

    num_chirps = filesize // (2 * num_ADCSamples * num_RX)

    reshaped = adcData[:filesize//4 * 4].reshape(-1, 4)
    r1 = reshaped[:,0] + 1j * reshaped[:,2]
    r2 = reshaped[:,1] + 1j * reshaped[:,3]
    tmp_new = np.column_stack((r1, r2)).flatten()

    tmp_new = tmp_new.reshape(num_chirps, num_RX, num_ADCSamples) # [num_chirps, num_RX, num_ADCSamples]
    tmp_new = tmp_new.transpose(1, 0, 2) # [num_RX, num_chirps, num_ADCSamples]

    tmp_new = tmp_new.reshape(num_RX, num_chirps // 2, 2, num_ADCSamples) # [num_RX, num_chirps // 2, 2, num_ADCSamples]
    tmp_new = tmp_new.transpose(0, 2, 1, 3) # [num_RX, 2, num_chirps // 2, num_ADCSamples]
    adcData_new = tmp_new.reshape(num_RX * 2, num_chirps // 2, num_ADCSamples)

    adcData = adcData_new

    adc_Data = {'adcData':adcData}

    sio.savemat(output_file, adc_Data)

if __name__ == "__main__":
    t0 = time.time()
    bin2mat('adc_data_Raw_0.bin', 'adc_data_new.mat', num_RX = 4, num_ADCSamples = 256)
    t1 = time.time()
    print(f'Optimized bin2mat.py cost time: {t1 - t0:.4f} s.')