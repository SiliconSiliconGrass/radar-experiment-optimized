import shutil
import os
#--------------------该脚本用于划分数据集-------------------------------------------
#刚开始把所有的文件放到./data/train/文件夹下
#根据给定的num数量，把./data/train/文件夹下的图像对应，放到new_path中，标签路径自动生成
#---------------------定义转移函数--------------------------------------------------
def remove_file(old_path, new_path,num,labels,data_paths):
    for label in labels:
        for data_path in data_paths:
            old_path1=old_path+label+'/'+data_path+'/'
            new_path1=new_path+label+'/'+data_path+'/'
            print(old_path1)
            print(new_path1)
            if  not os.path.exists(new_path1):#如果路径不存在
                os.makedirs(new_path1)        #那么加上没有的路径
            filelist = os.listdir(old_path1) #列出该目录下的所有文件,listdir返回的文件列表是不包含路径的。
            print(filelist)
            for file in filelist[-num:]:
                src = os.path.join(old_path1, file)
                dst = os.path.join(new_path1, file)
                print('src:', src)
                print('dst:', dst)
                shutil.move(src, dst)

if __name__ == '__main__':
    labels={'AA','BB','BF','CC','DD','DU','FB','FF','FL','FR','LL','LR','RL','RR','UD','UU'}
    data_paths=['AT_FW','AT_FY','RT','VT']
    old_path=r'./data/train/'
    new_path=r'./data/val/'
    remove_file(old_path, new_path,40,labels,data_paths)