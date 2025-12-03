import numpy as np
from scipy import signal, ndimage

def cfar(signal):
    N = len(signal)
    signal_cfar = np.zeros(N)
    Pfa = 1e-10
    n_train = 10  # 一侧的参考单元长度
    n_guard = 5  # 一侧的保护单元的长度

    for i in range(N):
        if n_train + n_guard < i < N - n_train - n_guard:
            a = 2 * n_train * (Pfa ** (-1 / (2 * n_train)) - 1)  # 门限因子
            nsum = np.sum(np.abs(signal[i - n_guard - n_train:i - n_guard]) ** 2) + np.sum(
                np.abs(signal[i + n_guard + 1:i + n_train + n_guard + 1]) ** 2)
            nsum = nsum / (2 * n_train)
            nsum = np.sqrt(a * nsum)
        elif i < n_train + n_guard + 1:  # 测量单元左侧参考单元内数据不足n_train个
            nsum = np.sum(np.abs(signal[i + n_guard + 1:i + n_train + n_guard + 1]) ** 2)
            n_tt = 0
            a = n_train * (Pfa ** (-1 / n_train) - 1)  # 门限因子
            if i > n_guard + 1:  # 进入if表示测试单元左侧数据个数大于n_guard个，小于n_guard+n_train个
                # nsum = nsum + np.sum(np.abs(signal[0:i - n_guard]))
                nsum = nsum + np.sum(np.abs(signal[0:i - n_guard]) ** 2) # new
                n_tt = i - n_guard - 1
                a = (n_train + n_tt) * (Pfa ** (-1 / (n_train + n_tt)) - 1)
            nsum = nsum / (n_train + n_tt)
            nsum = np.sqrt(a * nsum)
        elif i > N - n_train - n_guard - 1:  # 测量单元右侧参考单元内数据不足n_train个
            nsum = np.sum(np.abs(signal[i - n_guard - n_train:i - n_guard]) ** 2)
            n_tt = 0
            a = n_train * (Pfa ** (-1 / n_train) - 1) # 门限因子
            if i + n_guard < N+1:
                # nsum = nsum + sum(abs(signal[i + n_guard : N]))
                nsum = nsum + np.sum(np.abs(signal[i + n_guard + 1: N]) ** 2) # new
                n_tt = N - i - n_guard
                a = (n_train + n_tt) * (Pfa ** (-1/(n_train + n_tt)) - 1)
            # nsum = nsum/n_train + n_tt
            nsum = nsum / (n_train + n_tt) # new
            nsum = np.sqrt(a * nsum)
        signal_cfar[i] = nsum
    return signal_cfar


def cfar_scipy(signal_data, n_train=10, n_guard=5, Pfa=1e-10):
    """
    包含保护单元的CFAR的scipy实现 (不考虑边缘处理)
    
    Parameters:
    signal_data: 输入信号
    n_train: 一侧训练单元数量
    n_guard: 一侧保护单元数量  
    Pfa: 虚警概率
    """
    # 计算信号功率
    power = np.abs(signal_data) ** 2
    
    # 创建CFAR窗口 (训练单元为1，保护单元和检测单元为0)
    window_size = 2 * (n_train + n_guard) + 1
    cfar_window = np.ones(window_size)
    
    # 设置保护单元和检测单元区域为0
    guard_start = n_train
    guard_end = n_train + 2 * n_guard
    cfar_window[guard_start:guard_end+1] = 0
    
    # 归一化窗口
    cfar_window = cfar_window / np.sum(cfar_window)
    
    # 使用卷积计算背景噪声功率估计
    background_power = signal.convolve(power, cfar_window, mode='same')
    
    # 计算门限因子（考虑有效的训练单元数量）
    n_effective = 2 * n_train  # 有效的训练单元总数
    alpha = n_effective * (Pfa ** (-1 / n_effective) - 1)
    
    # 计算阈值
    signal_cfar = np.sqrt(alpha * background_power)

    return signal_cfar


def cfar_scipy_with_edge(signal_data, n_train=10, n_guard=5, Pfa=1e-10):
    """
    包含保护单元的CFAR的scipy实现 (考虑边缘处理)
    
    Parameters:
    signal_data: 输入信号
    n_train: 一侧训练单元数量
    n_guard: 一侧保护单元数量  
    Pfa: 虚警概率
    """
    N = len(signal_data)    
    signal_cfar = cfar_scipy(signal_data, n_train, n_guard, Pfa)

    # 左边缘处理
    for i in range(n_train + n_guard + 1):
        nsum = np.sum(np.abs(signal_data[i + n_guard + 1:i + n_train + n_guard + 1]) ** 2)
        n_tt = 0
        a = n_train * (Pfa ** (-1 / n_train) - 1)  # 门限因子
        if i > n_guard + 1:  # 进入if表示测试单元左侧数据个数大于n_guard个，小于n_guard+n_train个
            # nsum = nsum + np.sum(np.abs(signal[0:i - n_guard]))
            nsum = nsum + np.sum(np.abs(signal_data[0:i - n_guard]) ** 2) # new
            n_tt = i - n_guard - 1
            a = (n_train + n_tt) * (Pfa ** (-1 / (n_train + n_tt)) - 1)
        nsum = nsum / (n_train + n_tt)
        nsum = np.sqrt(a * nsum)

        signal_cfar[i] = nsum
    
    # 右边缘处理
    for i in range(N - n_train - n_guard, N):
        nsum = np.sum(np.abs(signal_data[i - n_guard - n_train:i - n_guard]) ** 2)
        n_tt = 0
        a = n_train * (Pfa ** (-1 / n_train) - 1) # 门限因子
        if i + n_guard < N+1:
            # nsum = nsum + sum(abs(signal[i + n_guard : N]))
            nsum = nsum + np.sum(np.abs(signal_data[i + n_guard + 1: N]) ** 2) # new
            n_tt = N - i - n_guard
            a = (n_train + n_tt) * (Pfa ** (-1/(n_train + n_tt)) - 1)
        # nsum = nsum/n_train + n_tt
        nsum = nsum / (n_train + n_tt) # new
        nsum = np.sqrt(a * nsum)
        signal_cfar[i] = nsum

    return signal_cfar


if __name__ == "__main__":
    # 生成测试数据
    np.random.seed(1142)
    signal_data = 1 * np.sin(3 * np.linspace(0, 10, 1000)) + 0.1 * np.random.randn(1000)
    
    # 应用CFAR
    import time

    t0 = time.time()
    threshold1 = cfar_scipy(signal_data)
    t1 = time.time()
    threshold2 = cfar(signal_data)
    t2 = time.time()
    threshold3 = cfar_scipy_with_edge(signal_data)
    t3 = time.time()

    print('CFAR scipy time: ', t1 - t0)
    print('CFAR time: ', t2 - t1)
    print('CFAR time: ', t3 - t2)
    
    # 可视化结果
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 6))
    plt.plot(signal_data, label='Original Signal')
    plt.plot(threshold1, label='CFAR Threshold1')
    plt.plot(threshold2, label='CFAR Threshold2')
    plt.plot(threshold3, label='CFAR Threshold3')

    plt.legend()
    plt.title('CFAR Detection')
    plt.show()