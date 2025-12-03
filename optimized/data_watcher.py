import os

import shutil

directory = r'C:/ti/mmwave_studio_02_01_01_00/mmWaveStudio/PostProc'

print(directory)

type_name = "D"
print(type_name)

while True:
    files = os.listdir(directory)
    if 'adc_data_Raw_0.bin' in files:
        i = 0
        while f'{type_name}_{i}.bin' in files:
            i += 1
        success = False
        while not success:
            try:
                os.rename(os.path.join(directory, 'adc_data_Raw_0.bin'), os.path.join(directory, f'{type_name}_{i}.bin'))
                success = True
            except:
                pass
        print(f'{type_name}_{i}.bin')
