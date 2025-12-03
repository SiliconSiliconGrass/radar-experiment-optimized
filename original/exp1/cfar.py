import numpy as np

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
                nsum = nsum + np.sum(np.abs(signal[0:i - n_guard]))
                n_tt = i - n_guard - 1
                a = (n_train + n_tt) * (Pfa ** (-1 / (n_train + n_tt)) - 1)
            nsum = nsum / (n_train + n_tt)
            nsum = np.sqrt(a * nsum)
        elif i > N - n_train - n_guard - 1:  # 测量单元右侧参考单元内数据不足n_train个
            nsum = np.sum(np.abs(signal[i - n_guard - n_train:i - n_guard]) ** 2)
            n_tt = 0
            a = n_train * (Pfa ** (-1 / n_train) - 1) # 门限因子
            if i + n_guard < N+1:
                nsum = nsum + sum(abs(signal[i + n_guard : N]))
                n_tt = N - i - n_guard
                a = (n_train + n_tt) * (Pfa ** (-1/(n_train + n_tt)) - 1)
            nsum = nsum/n_train + n_tt # 低级错误！！！
            nsum = np.sqrt(a * nsum)
        signal_cfar[i] = nsum
    return signal_cfar

if __name__ == "__main__":
    # 生成测试数据
    np.random.seed(1142)
    def gaussian_pulse(t, center=5, amplitude=1, width=1):
        return amplitude * np.exp(-((t - center) / width) ** 2)

    t = np.linspace(0, 1000, 1000)
    signal_data = gaussian_pulse(t, center=600, amplitude=2, width=5) + gaussian_pulse(t, center=300, amplitude=0.5, width=5) + 0.05 * np.random.randn(1000)
    
    import time

    # Pfa = 1e-6

    # 应用CFAR
    t0 = time.time()
    threshold1 = cfar(signal_data)
    t1 = time.time()

    import matplotlib.pyplot as plt
    plt.plot(t, signal_data, label='Original Signal')
    plt.plot(t, threshold1, label='CFAR Threshold')
    plt.legend()
    plt.show()