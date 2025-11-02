# eeg_conformer_staged_training_final_v13.py
# 我们正处在东京时间2025年7月29日，星期二上午。
# (最终修复: 回归到完全可控的自定义EEGConformer实现，彻底解决所有维度不匹配问题)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset, TensorDataset
from tqdm import tqdm
import numpy as np
import os
import logging
import sys

# 关键库导入
import optuna
from optuna.pruners import MedianPruner
from sklearn.metrics import accuracy_score
from einops import rearrange

# 动态导入用户自定义的Dataset
sys.path.append('/kaggle/input/data-eeg')
from data.data_utils import EEGDataset

# ================================================================
# 1. 日志记录设置
# ================================================================
log_file_path = "/kaggle/working/training_log.log"
if os.path.exists(log_file_path):
    os.remove(log_file_path)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file_path, mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger()


# ================================================================
# 2. 自洽的模型定义 (核心修复)
# ================================================================

class Rearrange(nn.Module):
    def __init__(self, pattern): super().__init__(); self.pattern = pattern

    def forward(self, x): return rearrange(x, self.pattern)


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40, n_chans=24, dropout=0.5):
        super().__init__()
        self.shallownet = nn.Sequential(
            Rearrange('b c t -> b 1 c t'),
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (n_chans, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            Rearrange('b c 1 t -> b t c'),  # (B, T, D)
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.shallownet(x)


class ConformerBlock(nn.Module):
    def __init__(self, dim, n_heads, ff_dim, kernel_size, dropout=0.5):
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, ff_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(ff_dim, dim), nn.Dropout(dropout)
        )
        self.attn_block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True),
        )
        self.conv_block = nn.Sequential(
            nn.LayerNorm(dim), Rearrange('b t d -> b d t'),
            nn.Conv1d(dim, dim * 2, 1), nn.GLU(dim=1),
            nn.Conv1d(dim, dim, kernel_size, padding='same', groups=dim),
            nn.BatchNorm1d(dim), nn.SiLU(), nn.Conv1d(dim, dim, 1),
            nn.Dropout(dropout), Rearrange('b d t -> b t d'),
        )
        self.ff2 = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, ff_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(ff_dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.ff1(x) + x
        attn_input = self.attn_block[0](x)
        attn_out, _ = self.attn_block[1](attn_input, attn_input, attn_input)
        x = attn_out + x
        x = self.conv_block(x) + x
        x = self.ff2(x) + x
        return x


class EEGConformerFeatureExtractor(nn.Module):
    def __init__(self, n_chans=24, emb_size=40, n_heads=8, ff_dim=128, n_layers=3, kernel_size=31, dropout=0.5):
        super().__init__()
        self.patch_embedding = PatchEmbedding(emb_size, n_chans, dropout)
        self.layers = nn.ModuleList(
            [ConformerBlock(emb_size, n_heads, ff_dim, kernel_size, dropout) for _ in range(n_layers)])
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(emb_size, 26)  # A temporary classifier for Stage 1

    def forward(self, x, return_features=False):
        x = self.patch_embedding(x)
        for layer in self.layers:
            x = layer(x)
        if return_features:
            return x
        # Stage 1 classification logic
        x = x.permute(0, 2, 1)
        x = self.pooling(x).squeeze(-1)
        return self.classifier(x)


class AttentionClassifierHead(nn.Module):
    def __init__(self, emb_size, n_classes, n_heads, dim_feedforward, dropout):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_size, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(emb_size, n_classes)

    def forward(self, x):
        x = self.transformer_encoder(x)
        x = x.permute(0, 2, 1)
        x = self.pooling(x).squeeze(-1)
        return self.classifier(x)


class FullModel(nn.Module):
    def __init__(self, conformer_params, head_params):
        super().__init__()
        self.feature_extractor = EEGConformerFeatureExtractor(**conformer_params)
        self.classifier_head = AttentionClassifierHead(**head_params)

    def forward(self, x):
        features = self.feature_extractor(x, return_features=True)
        return self.classifier_head(features)


# ================================================================
# 3. 训练配置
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
    lr_finetune = 1e-5
    final_weights_path = "/kaggle/working/full_model_final.pth"
    batch_size = 32
    n_classes = 26
    n_chans = 24
    n_times = 801

    conformer_params = {
        "n_chans": n_chans, "emb_size": 40, "n_heads": 8, "ff_dim": 128,
        "n_layers": 3, "kernel_size": 31, "dropout": 0.5
    }


# ================================================================
# 4. 核心函数：训练、调参、评估
# ================================================================

def run_epoch(model, loader, criterion, optimizer, device, is_training, is_stage1=False):
    model.train(is_training)
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            if is_training: optimizer.zero_grad()

            # Stage 1 uses the internal classifier of the feature extractor
            outputs = model(batch_x, return_features=False) if is_stage1 else model(batch_x)
            loss = criterion(outputs, batch_y)

            if is_training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

    return total_loss / len(loader), correct / total


def train_feature_extractor(config, train_loader, val_loader, device):
    logger.info("=" * 30 + "\n STAGE 1: Pre-training EEGConformer Feature Extractor \n" + "=" * 30)

    model = EEGConformerFeatureExtractor(**config.conformer_params).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.stage1_lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(config.stage1_epochs):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, is_training=True,
                                          is_stage1=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device, is_training=False, is_stage1=True)

        logger.info(
            f"Epoch {epoch + 1}/{config.stage1_epochs} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.stage1_weights_path)
            logger.info(f"-> Best model weights saved to {config.stage1_weights_path} with accuracy: {val_acc:.4f}")


def objective(trial, config, train_dataset, val_dataset, device):
    head_params = {
        "emb_size": config.conformer_params['emb_size'], "n_classes": config.n_classes,
        "n_heads": trial.suggest_categorical("n_heads", [4, 8, 10]),
        "dim_feedforward": trial.suggest_int("dim_feedforward", 128, 512, step=64),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5)
    }

    model = FullModel(config.conformer_params, head_params).to(device)
    model.feature_extractor.load_state_dict(torch.load(config.stage1_weights_path, map_location=device), strict=False)
    for param in model.feature_extractor.parameters(): param.requires_grad = False

    optimizer = optim.Adam(model.classifier_head.parameters(), lr=config.lr_head)
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    for epoch in range(config.optuna_epochs):
        run_epoch(model, train_loader, criterion, optimizer, device, is_training=True)

    _, val_acc = run_epoch(model, val_loader, criterion, None, device, is_training=False)
    trial.report(val_acc, epoch)
    if trial.should_prune(): raise optuna.exceptions.TrialPruned()
    return val_acc


def train_final_model(config, best_params, train_loader, val_loader, device):
    logger.info("=" * 30 + "\n STAGE 3: Training Final Model with Best Hyperparameters \n" + "=" * 30)

    head_params = {"emb_size": config.conformer_params['emb_size'], "n_classes": config.n_classes, **best_params}
    model = FullModel(config.conformer_params, head_params).to(device)
    model.feature_extractor.load_state_dict(torch.load(config.stage1_weights_path, map_location=device), strict=False)
    criterion = nn.CrossEntropyLoss()

    logger.info("--- Part 3a: Training only the attention head ---")
    for param in model.feature_extractor.parameters(): param.requires_grad = False
    optimizer = optim.Adam(model.classifier_head.parameters(), lr=config.lr_head)
    for epoch in range(config.final_epochs_head):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, is_training=True)
        logger.info(
            f"Head Training Epoch {epoch + 1}/{config.final_epochs_head} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")

    logger.info("--- Part 3b: Unfreezing and fine-tuning the full model ---")
    for param in model.feature_extractor.parameters(): param.requires_grad = True
    optimizer = optim.Adam(model.parameters(), lr=config.lr_finetune)

    best_val_acc = 0.0
    for epoch in range(config.final_epochs_finetune):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, is_training=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device, is_training=False)
        logger.info(
            f"Finetune Epoch {epoch + 1}/{config.final_epochs_finetune} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.final_weights_path)
            logger.info(f"-> Best final model saved to {config.final_weights_path}")


# ================================================================
# 5. 主程序入口
# ================================================================
def main():
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"主程序启动，使用设备: {device}")

    subset_loaded = torch.load(config.data_path, map_location=device, weights_only=False)
    logger.info("数据集加载完毕。")

    logger.info("正在进行数据标准化...")
    original_dataset = subset_loaded.dataset
    indices = subset_loaded.indices
    data_X, data_y = original_dataset.X[indices], original_dataset.y[indices]

    mean = data_X.mean(axis=(0, 2), keepdims=True)
    std = data_X.std(axis=(0, 2), keepdims=True)
    normalized_data_X = (data_X - mean) / (std + 1e-8)

    tensor_dataset = TensorDataset(normalized_data_X.float(), data_y.long())

    val_split = 0.2
    dataset_size = len(tensor_dataset)
    val_size = int(np.floor(val_split * dataset_size))
    train_size = dataset_size - val_size
    train_dataset, val_dataset = random_split(tensor_dataset, [train_size, val_size])
    logger.info(f"数据划分完成 -> 训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    train_feature_extractor(config, train_loader, val_loader, device)

    logger.info("=" * 30 + "\n STAGE 2: Hyperparameter Tuning for Attention Head \n" + "=" * 30)
    study = optuna.create_study(direction="maximize", pruner=MedianPruner())
    study.optimize(
        lambda trial: objective(trial, config, train_dataset, val_dataset, device),
        n_trials=config.optuna_trials,
        show_progress_bar=True
    )

    logger.info(f"调参完成！最佳试验 Trial #{study.best_trial.number}:")
    logger.info(f"  验证准确率: {study.best_trial.value:.4f}")
    logger.info(f"  最佳超参数: {study.best_trial.params}")

    train_final_model(config, study.best_trial.params, train_loader, val_loader, device)

    logger.info("=" * 30 + "\n所有训练阶段完成！\n" + "=" * 30)
    logger.info("正在加载最佳模型进行最终评估...")

    best_params = study.best_trial.params
    head_params = {"emb_size": config.conformer_params['emb_size'], "n_classes": config.n_classes, **best_params}

    final_model = FullModel(config.conformer_params, head_params).to(device)
    final_model.load_state_dict(torch.load(config.final_weights_path, map_location=device))

    _, final_accuracy = run_epoch(final_model, val_loader, nn.CrossEntropyLoss(), None, device, is_training=False)
    logger.info(f"** 最终模型在验证集上的准确率为: {final_accuracy:.4f} **")
    logger.info(f"最终模型权重保存在: {config.final_weights_path}")
    logging.shutdown()


if __name__ == '__main__':
    main()