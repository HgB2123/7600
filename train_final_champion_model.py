# train_final_champion_model.py
# 我们正处在东京时间2025年7月28日，星期一上午。
# (修复了与自定义EEGDataset类不兼容的AttributeError)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import numpy as np
import random
import os

# 从braindecode导入官方模型
from braindecode.models import EEGConformer

# 按照您的要求，添加此行导入，以确保torch.load可以正确反序列化对象
from data.data_utils import EEGDataset


# ================================================================
# 1. 在线数据增强函数 (可在此处扩充)
# ================================================================
def augment_data(batch_x):
    """
    对一个批次的EEG数据进行在线数据增强。
    Args:
        batch_x (Tensor): 形状为 (batch_size, channels, timepoints) 的输入张量。
    Returns:
        Tensor: 增强后的数据张量。
    """
    augmented_batch = batch_x.clone()
    for i in range(augmented_batch.shape[0]):
        # 随机决定是否应用每种增强

        # 示例1: 50%的概率添加高斯噪声
        if random.random() > 0.5:
            noise = torch.randn_like(augmented_batch[i]) * 0.01
            augmented_batch[i] += noise

        # 示例2: 50%的概率进行幅度缩放
        if random.random() > 0.5:
            scaler = 0.8 + 0.4 * random.random()  # 缩放因子在 [0.8, 1.2] 之间
            augmented_batch[i] *= scaler

    return augmented_batch


# ================================================================
# 2. EarlyStopping类
# ================================================================
class EarlyStopping:
    """当验证集准确率在patience个轮次内没有提升时，提前终止训练并保存最佳模型。"""

    def __init__(self, patience=50, verbose=True, path='best_model.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_accuracy = 0.0
        self.path = path

    def __call__(self, val_accuracy, model):
        score = val_accuracy
        if self.best_score is None or score > self.best_score:
            if self.verbose:
                tqdm.write(
                    f'Validation accuracy increased ({self.best_accuracy:.4f} --> {val_accuracy:.4f}). Saving model...')
            torch.save(model.state_dict(), self.path)
            self.best_score = score
            self.best_accuracy = val_accuracy
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                tqdm.write(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True


# ================================================================
# 3. 训练配置与最佳参数
# ================================================================
class Config:
    # --- 数据路径 ---
    train_data_path = '/kaggle/input/data-eeg/data/train_dataset.pth'
    val_data_path = '/kaggle/input/data-eeg/data/val_dataset.pth'

    # --- 从Optuna找到的最佳EEGConformer超参数 (来自18.2%那次运行) ---
    lr = 0.0004513
    weight_decay = 0.0008358
    att_drop_prob = 0.4695
    label_smoothing = 0.1290

    # --- 固定的最佳模型架构 ---
    n_filters_time = 64
    att_depth = 3
    att_heads = 16

    # --- 训练设置 ---
    batch_size = 32
    epochs = 500
    patience = 50
    checkpoint_path = './EEGConformer_Champion_Model.pth'
    log_file = './final_training_log.csv'


# ================================================================
# 4. 主训练函数
# ================================================================
def main(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据
    try:
        train_subset = torch.load(config.train_data_path, weights_only=False)
        val_subset = torch.load(config.val_data_path, weights_only=False)
        print("数据集加载完毕。")
    except Exception as e:
        print(f"错误: 无法加载数据: {e}。请检查路径或文件。")
        return

    # --- 数据标准化 (已修正) ---
    print("正在进行数据标准化...")
    # 从Subset中获取完整的EEGDataset对象
    full_train_dataset = train_subset.dataset
    train_indices = train_subset.indices

    # [FIXED]: 根据EEGDataset的定义，从 .X 属性访问数据
    train_data_tensor = full_train_dataset.X[train_indices]

    # 计算均值和标准差
    mean = train_data_tensor.mean(axis=(0, 2), keepdims=True)
    std = train_data_tensor.std(axis=(0, 2), keepdims=True)

    # [FIXED]: 对完整的 .X 张量进行标准化
    full_dataset_X = (full_train_dataset.X - mean) / (std + 1e-8)
    # [FIXED]: 从 .y 属性获取标签
    full_dataset_y = full_train_dataset.y

    # 创建一个新的、标准化的TensorDataset，后续流程将基于这个更标准的数据结构
    normalized_dataset = TensorDataset(full_dataset_X, full_dataset_y)

    # 使用原来的索引来创建标准化的Subset
    train_dataset = Subset(normalized_dataset, train_subset.indices)
    val_dataset = Subset(normalized_dataset, val_subset.indices)

    print("数据标准化完成。")

    num_classes = len(torch.unique(full_dataset_y))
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

    print("=" * 60 + "\n开始最终模型“毕业”训练...\n" + "=" * 60)

    for epoch in range(config.epochs):
        model.train()
        total_train_loss = 0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs} [训练]")

        for inputs, labels in train_pbar:
            # 在线数据增强
            inputs = augment_data(inputs)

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
# 5. 主程序入口
# ================================================================
if __name__ == "__main__":
    config = Config()
    main(config)