# -*- coding: utf-8 -*-
"""
数据处理工具 (Data Utilities)
===========================
该文件包含所有数据处理相关的共享类，例如自定义的Dataset。
其他脚本将从这里导入所需的类。
"""
import torch
from torch.utils.data import Dataset
import scipy.io
import numpy as np

class EEGDataset(Dataset):
    """用于加载和预处理EEG .mat文件的PyTorch数据集类。"""
    def __init__(self, mat_file_path):
        mat_data = scipy.io.loadmat(mat_file_path)
        eeg_data, labels = mat_data['data'], mat_data['label']
        eeg_data = np.transpose(eeg_data, (2, 0, 1))
        labels = labels.ravel() - 1
        self.X = torch.tensor(eeg_data, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)
        self.num_classes = len(np.unique(labels))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
