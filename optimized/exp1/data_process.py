from RDimaging import plot_RD
from ATimaging import plot_AT
from bin2mat import bin2mat

from tqdm import tqdm
import os
import time

try:
    os.mkdir('figs')
except FileExistsError:
    pass

try:
    os.mkdir('mat')
except FileExistsError:
    pass

for filename in tqdm(os.listdir('bin')):
    if filename.endswith('.bin'):
        t0 = time.time()
        bin2mat(os.path.join('bin', filename), os.path.join('mat', filename.replace('.bin', '.mat')))
        t1 = time.time()
        print('bin2mat time: ', t1 - t0)
        
        t0 = time.time()

        dirname = os.path.join('figs', filename.replace('.bin', ''))
        try:
            os.mkdir(dirname)
        except FileExistsError:
            pass

        plot_RD(os.path.join('mat', filename.replace('.bin', '.mat')), os.path.join(dirname, filename.replace('.bin', '')))
        plot_AT(os.path.join('mat', filename.replace('.bin', '.mat')), os.path.join(dirname, filename.replace('.bin', '')))
        t1 = time.time()
        print('plot time: ', t1 - t0)
