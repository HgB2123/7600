# train_with_augmentation.py
# 我们正处在东京时间2025年7月28日，星期一中午。
# 最终版训练脚本，集成了在线数据增强功能。

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import numpy as np
import random
import os

# 从braindecode导入官方模型
from braindecode.models import EEGConformer

# 假设您的自定义数据集类定义在一个可以访问的路径
# 如果torch.load可以成功加载，说明这个导入在环境中是有效的
from data.data_utils import EEGDataset


# ================================================================
# 1. 在线数据增强函数定义
# ================================================================
def add_gaussian_noise(eeg_sample, std_dev=0.01):
    """向EEG样本添加高斯噪声"""
    noise = torch.randn_like(eeg_sample) * std_dev
    return eeg_sample + noise


def scale_amplitude(eeg_sample, min_scale=0.8, max_scale=1.2):
    """随机缩放EEG样本的幅度"""
    scaler = torch.tensor(np.random.uniform(min_scale, max_scale), dtype=eeg_sample.dtype, device=eeg_sample.device)
    return eeg_sample * scaler


def time_shift(eeg_sample, max_shift_ratio=0.1):
    """随机时间偏移EEG样本"""
    n_channels, n_timepoints = eeg_sample.shape
    max_shift = int(n_timepoints * max_shift_ratio)
    shift = np.random.randint(-max_shift, max_shift)
    return torch.roll(eeg_sample, shifts=shift, dims=1)


def channel_dropout(eeg_sample, max_dropout_channels=3):
    """随机丢弃（置零）几个通道"""
    n_channels, _ = eeg_sample.shape
    num_dropout = np.random.randint(1, max_dropout_channels + 1)
    dropout_channels = np.random.choice(n_channels, num_dropout, replace=False)

    augmented_sample = eeg_sample.clone()
    augmented_sample[dropout_channels, :] = 0
    return augmented_sample


# ================================================================
# 2. 集成了数据增强的自定义Dataset类
# ================================================================
class AugmentedEEGDataset(Dataset):
    """
    一个接收已标准化的数据张量，并能够动态应用数据增强的PyTorch数据集类。
    """

    def __init__(self, data_tensor, labels_tensor, augment=False):
        self.X = data_tensor
        self.y = labels_tensor
        self.augment = augment

        self.augmentation_pipeline = [
            add_gaussian_noise,
            scale_amplitude,
            time_shift,
            channel_dropout
        ]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        sample_x = self.X[idx]
        sample_y = self.y[idx]

        if self.augment:
            # 随机选择应用1到2种增强方法
            num_to_apply = random.randint(1, 2)
            chosen_augmentations = random.sample(self.augmentation_pipeline, num_to_apply)
            for aug_func in chosen_augmentations:
                sample_x = aug_func(sample_x)

        return sample_x, sample_y


# ================================================================
# 3. EarlyStopping类
# ================================================================
class EarlyStopping:
    def __init__(self, patience=50, verbose=True, path='best_model.pth'):
        self.patience, self.verbose, self.path = patience, verbose, path
        self.counter, self.best_score, self.early_stop, self.best_accuracy = 0, None, False, 0.0

    def __call__(self, val_accuracy, model):
        score = val_accuracy
        if self.best_score is None or score > self.best_score:
            if self.verbose:
                tqdm.write(
                    f'Validation accuracy increased ({self.best_accuracy:.4f} --> {val_accuracy:.4f}). Saving model...')
            torch.save(model.state_dict(), self.path)
            self.best_score, self.best_accuracy, self.counter = score, val_accuracy, 0
        else:
            self.counter += 1
            if self.verbose:
                tqdm.write(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True


# ================================================================
# 4. 训练配置与最佳参数
# ================================================================
class Config:
    train_data_path = '/kaggle/input/data-eeg/data/train_dataset.pth'
    val_data_path = '/kaggle/input/data-eeg/data/val_dataset.pth'
    lr = 0.0004513
    weight_decay = 0.0008358
    att_drop_prob = 0.4695
    label_smoothing = 0.1290
    n_filters_time = 64
    att_depth = 3
    att_heads = 16
    batch_size = 32
    epochs = 500
    patience = 50
    checkpoint_path = './EEGConformer_Augmented_Best.pth'
    log_file = './augmented_training_log.csv'


# ================================================================
# 5. 主训练函数
# ================================================================
def main(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        train_subset_loaded = torch.load(config.train_data_path, weights_only=False)
        val_subset_loaded = torch.load(config.val_data_path, weights_only=False)
        print("数据集加载完毕。")
    except Exception as e:
        print(f"错误: 无法加载数据: {e}。")
        return

    # --- 数据提取与标准化 ---
    print("正在进行数据标准化...")
    full_dataset_obj = train_subset_loaded.dataset
    train_indices = train_subset_loaded.indices
    val_indices = val_subset_loaded.indices

    # 提取所有数据和标签
    all_data_X = full_dataset_obj.X
    all_data_y = full_dataset_obj.y

    # 仅使用训练集数据计算均值和标准差
    train_data_tensor = all_data_X[train_indices]
    mean = train_data_tensor.mean(axis=(0, 2), keepdims=True)
    std = train_data_tensor.std(axis=(0, 2), keepdims=True)

    # 对整个数据集进行标准化
    normalized_data_X = (all_data_X - mean) / (std + 1e-8)

    # 提取标准化后的训练和验证数据
    final_train_X = normalized_data_X[train_indices]
    final_train_y = all_data_y[train_indices]
    final_val_X = normalized_data_X[val_indices]
    final_val_y = all_data_y[val_indices]

    # --- 创建应用了增强的数据集实例 ---
    # 训练集开启增强
    train_dataset = AugmentedEEGDataset(final_train_X, final_train_y, augment=True)
    # 验证集关闭增强
    val_dataset = AugmentedEEGDataset(final_val_X, final_val_y, augment=False)
    print("数据标准化与增强型数据集创建完成。")

    num_classes = len(torch.unique(all_data_y))
    n_channels = 24
    n_times = 801

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = EEGConformer(
        n_chans=n_channels, n_outputs=num_classes, n_times=n_times,
        n_filters_time=config.n_filters_time, att_depth=config.att_depth,
        att_heads=config.att_heads, att_drop_prob=config.att_drop_prob,
        final_fc_length='auto'
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    early_stopping = EarlyStopping(patience=config.patience, path=config.checkpoint_path)

    with open(config.log_file, "w") as f:
        f.write("epoch,train_loss,val_loss,val_acc,lr\n")

    print("=" * 60 + "\n开始应用数据增强进行最终模型训练...\n" + "=" * 60)

    for epoch in range(config.epochs):
        model.train()
        total_train_loss = 0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs} [训练]")
        for inputs, labels in train_pbar:
            # 数据增强已在Dataset的__getitem__中自动完成
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            train_pbar.set_postfix(loss=loss.item())

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss, all_preds, all_labels = 0, [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                all_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        current_lr = optimizer.param_groups[0]['lr']

        log_msg = (f"Epoch {epoch + 1}/{config.epochs} | Train Loss: {avg_train_loss:.4f} | "
                   f"Val Loss: {avg_val_loss:.4f} | Val Acc: {accuracy:.4f} | LR: {current_lr:.6f}")
        tqdm.write(log_msg)
        with open(config.log_file, "a") as f:
            f.write(f"{epoch + 1},{avg_train_loss:.4f},{avg_val_loss:.4f},{accuracy:.4f},{current_lr:.6f}\n")

        scheduler.step()
        early_stopping(accuracy, model)
        if early_stopping.early_stop:
            tqdm.write("早停机制触发，训练结束！")
            break

    print("=" * 60)
    print("最终训练完成！")
    print(f"最佳模型已保存在: {config.checkpoint_path}")
    print(f"最高验证集准确率: {early_stopping.best_accuracy:.4f}")
    print(f"详细日志已保存在: {config.log_file}")


# ================================================================
# 6. 主程序入口
# ================================================================
if __name__ == "__main__":
    config = Config()
    main(config)