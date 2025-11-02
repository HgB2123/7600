# eeg_conformer_staged_training_autotune_fixed.py
# 我们正处在东京时间2025年7月28日，星期一下午。
# (修复了Subset数据加载问题和模型维度配置)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Subset, random_split
from tqdm import tqdm
import numpy as np
import os
import logging
from einops import rearrange
import optuna
from optuna.pruners import MedianPruner

# 尝试导入用户的自定义Dataset类
try:
    from data.data_utils import EEGDataset
except ImportError:
    class EEGDataset:
        pass

# ================================================================
# 0. 日志记录设置
# ================================================================
# 设置日志记录器，同时输出到控制台和文件
log_file_path = "/kaggle/working/training_log.log"
# 如果文件已存在，则删除，以确保日志从头开始
if os.path.exists(log_file_path):
    os.remove(log_file_path)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file_path),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger()


# ================================================================
# 1. EEGConformer 模型定义 (用作特征提取器)
# ================================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, drop_out_rate):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                              padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(p=drop_out_rate)

    def forward(self, x):
        return self.dropout(F.elu(self.bn(self.conv(x))))


class SeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                                   groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ConformerBlock(nn.Module):
    def __init__(self, emb_size, n_heads, ff_dim_factor, kernel_size, drop_out_rate):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(emb_size)
        self.attention = nn.MultiheadAttention(embed_dim=emb_size, num_heads=n_heads, dropout=drop_out_rate,
                                               batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(emb_size, emb_size * ff_dim_factor),
            nn.GELU(),
            nn.Dropout(p=drop_out_rate),
            nn.Linear(emb_size * ff_dim_factor, emb_size),
            nn.Dropout(p=drop_out_rate)
        )
        self.conv_block = nn.Sequential(
            nn.LayerNorm(emb_size),
            # Rearrange for conv: (B, T, D) -> (B, D, T)
            Rearrange('b t d -> b d t'),
            nn.Conv1d(emb_size, emb_size * 2, kernel_size=1),
            nn.GLU(dim=1),
            SeparableConv1d(emb_size, emb_size, kernel_size=kernel_size, stride=1, padding=kernel_size // 2),
            nn.BatchNorm1d(emb_size),
            nn.GELU(),
            nn.Conv1d(emb_size, emb_size, kernel_size=1),
            nn.Dropout(p=drop_out_rate),
            # Rearrange back: (B, D, T) -> (B, T, D)
            Rearrange('b d t -> b t d'),
        )
        self.layer_norm2 = nn.LayerNorm(emb_size)

    def forward(self, x):
        # Attention sub-layer
        res = x
        x = self.layer_norm1(x)
        x, _ = self.attention(x, x, x)
        x = x + res

        # Conv sub-layer
        res = x
        x = self.conv_block(x)
        x = x + res

        # Feed-forward sub-layer
        res = x
        x = self.layer_norm2(self.feed_forward(x) + x)
        return x


# A simple layer to handle tensor dimension rearrangements
class Rearrange(nn.Module):
    def __init__(self, pattern):
        super().__init__()
        self.pattern = pattern

    def forward(self, x):
        return rearrange(x, self.pattern)


class EEGConformer(nn.Module):
    def __init__(self, n_channels, n_classes, n_conv_layers=3, n_conformer_layers=3, emb_size=40,
                 n_heads=8, ff_dim_factor=4, kernel_size=31, conv_kernel_size=7, conv_stride=2,
                 drop_out_rate=0.5, return_features=False):
        super().__init__()
        self.return_features = return_features
        self.conv_layers = nn.ModuleList()

        in_ch = n_channels
        out_ch = emb_size
        # The first layer should handle the channels correctly
        self.conv_layers.append(ConvBlock(n_channels, emb_size, conv_kernel_size, conv_stride, drop_out_rate))
        for _ in range(n_conv_layers - 1):
            self.conv_layers.append(ConvBlock(emb_size, emb_size, conv_kernel_size, conv_stride, drop_out_rate))

        self.conformer_layers = nn.ModuleList([
            ConformerBlock(emb_size, n_heads, ff_dim_factor, kernel_size, drop_out_rate)
            for _ in range(n_conformer_layers)
        ])

        self.classifier = nn.Linear(emb_size, n_classes)

    def forward(self, x):
        # x is (B, C, T)
        for layer in self.conv_layers:
            x = layer(x)

        x = x.permute(0, 2, 1)  # (B, D, T_new) -> (B, T_new, D)
        for layer in self.conformer_layers:
            x = layer(x)

        if self.return_features:
            return x

        x = torch.mean(x, dim=1)
        x = self.classifier(x)
        return x


# ================================================================
# 2. 新模型：注意力分类头与完整模型
# ================================================================

class AttentionClassifierHead(nn.Module):
    def __init__(self, emb_size, n_classes, n_heads, dim_feedforward, dropout):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_size, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(emb_size, n_classes)

    def forward(self, x):
        x = self.transformer_encoder(x)
        x = x.permute(0, 2, 1)
        x = self.pooling(x).squeeze(-1)
        x = self.classifier(x)
        return x


class FullModel(nn.Module):
    def __init__(self, conformer_config, head_config):
        super().__init__()
        self.feature_extractor = EEGConformer(**conformer_config, return_features=True)
        self.classifier_head = AttentionClassifierHead(**head_config)

    def forward(self, x):
        features = self.feature_extractor(x)
        output = self.classifier_head(features)
        return output


# ================================================================
# 3. 训练与调参配置
# ================================================================

class Config:
    data_path = '/kaggle/input/data-eeg/data/train_dataset.pth'
    stage1_epochs = 75
    stage1_lr = 1e-3
    stage1_weights_path = "/kaggle/working/conformer_feature_extractor.pth"
    optuna_epochs = 15
    optuna_trials = 30
    final_epochs_head = 50
    final_epochs_finetune = 100
    lr_head = 1e-3
    lr_finetune = 1e-5  # Significantly smaller learning rate for fine-tuning
    final_weights_path = "/kaggle/working/full_model_final.pth"

    batch_size = 32
    n_classes = 26

    conformer_config = {
        "n_channels": 24,  # EEG channels
        "n_classes": n_classes,
        "emb_size": 40,
        "n_heads": 8,
        "kernel_size": 31,
        "drop_out_rate": 0.5
    }


# ================================================================
# 4. 训练与调参的核心函数
# ================================================================

def train_feature_extractor(config, train_loader, val_loader, device):
    logger.info("=" * 30)
    logger.info(" STAGE 1: Pre-training EEGConformer Feature Extractor ")
    logger.info("=" * 30)

    model = EEGConformer(**config.conformer_config, return_features=False).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.stage1_lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(config.stage1_epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Stage 1 - Epoch {epoch + 1}/{config.stage1_epochs}")
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        val_acc = correct / total
        logger.info(f"Epoch {epoch + 1} | Validation Accuracy: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.stage1_weights_path)
            logger.info(f"Best model weights saved to {config.stage1_weights_path} with accuracy: {val_acc:.4f}")


def objective(trial, config, train_dataset, val_dataset, device):
    head_config = {
        "emb_size": config.conformer_config["emb_size"],
        "n_classes": config.n_classes,
        "n_heads": trial.suggest_categorical("n_heads", [4, 8, 10]),
        "dim_feedforward": trial.suggest_int("dim_feedforward", 128, 512, step=64),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5)
    }

    model = FullModel(config.conformer_config, head_config).to(device)

    try:
        backbone_weights = torch.load(config.stage1_weights_path, map_location=device)
        backbone_weights = {k: v for k, v in backbone_weights.items() if "classifier" not in k}
        model.feature_extractor.load_state_dict(backbone_weights, strict=False)
    except Exception as e:
        logger.error(f"Trial {trial.number}: Could not load backbone weights: {e}")
        return 0.0

    for param in model.feature_extractor.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(model.classifier_head.parameters(), lr=config.lr_head)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    for epoch in range(config.optuna_epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

    return correct / total


def train_final_model(config, best_params, train_dataset, val_dataset, device):
    logger.info("=" * 30)
    logger.info(" STAGE 3: Training Final Model with Best Hyperparameters ")
    logger.info("=" * 30)

    head_config = {
        "emb_size": config.conformer_config["emb_size"],
        "n_classes": config.n_classes,
        "n_heads": best_params["n_heads"],
        "dim_feedforward": best_params["dim_feedforward"],
        "dropout": best_params["dropout"]
    }

    model = FullModel(config.conformer_config, head_config).to(device)

    backbone_weights = torch.load(config.stage1_weights_path, map_location=device)
    backbone_weights = {k: v for k, v in backbone_weights.items() if "classifier" not in k}
    model.feature_extractor.load_state_dict(backbone_weights, strict=False)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=2)
    criterion = nn.CrossEntropyLoss()

    # --- Part 1: Train only the head ---
    logger.info("--- Part 3a: Training only the attention head ---")
    for param in model.feature_extractor.parameters():
        param.requires_grad = False
    optimizer = optim.Adam(model.classifier_head.parameters(), lr=config.lr_head)

    for epoch in range(config.final_epochs_head):
        model.train()
        pbar = tqdm(train_loader, desc=f"Final (Head) - Epoch {epoch + 1}/{config.final_epochs_head}")
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    # --- Part 2: Fine-tune the full model ---
    logger.info("--- Part 3b: Unfreezing and fine-tuning the full model ---")
    for param in model.feature_extractor.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(model.parameters(), lr=config.lr_finetune)

    best_val_acc = 0.0
    for epoch in range(config.final_epochs_finetune):
        model.train()
        pbar = tqdm(train_loader, desc=f"Final (Finetune) - Epoch {epoch + 1}/{config.final_epochs_finetune}")
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        val_acc = correct / total
        logger.info(f"Epoch {epoch + 1} | Validation Accuracy: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.final_weights_path)
            logger.info(f"Best final model saved to {config.final_weights_path} with accuracy: {val_acc:.4f}")


# ================================================================
# 5. 主程序入口
# ================================================================

def main():
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"主程序启动，使用设备: {device}")

    try:
        # 关键修复点：加载非纯权重文件时，必须设置 weights_only=False
        subset_loaded = torch.load(config.data_path, weights_only=False)
        logger.info("数据集加载完毕。")
    except Exception as e:
        logger.error(f"错误: 无法加载数据: {e}。")
        return

    logger.info("正在进行数据标准化...")
    # [FIXED] Correctly access data from Subset object
    original_dataset = subset_loaded.dataset
    indices = subset_loaded.indices
    data_X = original_dataset.X[indices]
    data_y = original_dataset.y[indices]

    mean = data_X.mean(axis=(0, 2), keepdims=True)
    std = data_X.std(axis=(0, 2), keepdims=True)
    normalized_data_X = (data_X - mean) / (std + 1e-8)

    tensor_dataset = TensorDataset(torch.Tensor(normalized_data_X), torch.LongTensor(data_y))

    val_split = 0.2
    dataset_size = len(tensor_dataset)
    val_size = int(np.floor(val_split * dataset_size))
    train_size = dataset_size - val_size
    train_dataset, val_dataset = random_split(tensor_dataset, [train_size, val_size])
    logger.info(f"数据划分完成 -> 训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=2)

    train_feature_extractor(config, train_loader, val_loader, device)

    logger.info("=" * 30)
    logger.info(" STAGE 2: Hyperparameter Tuning for Attention Head ")
    logger.info("=" * 30)
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, config, train_dataset, val_dataset, device),
        n_trials=config.optuna_trials,
        show_progress_bar=True
    )

    logger.info("调参完成！")
    logger.info(f"最佳试验 Trial #{study.best_trial.number}:")
    logger.info(f"  验证准确率: {study.best_trial.value:.4f}")
    logger.info("  最佳超参数: ")
    for key, value in study.best_trial.params.items():
        logger.info(f"    {key}: {value}")

    train_final_model(config, study.best_trial.params, train_dataset, val_dataset, device)

    logger.info("=" * 30)
    logger.info("所有训练阶段完成！")
    logger.info(f"最终模型权重保存在: {config.final_weights_path}")
    logger.info(f"详细日志保存在: {log_file_path}")
    logger.info("=" * 30)


if __name__ == '__main__':
    main()
