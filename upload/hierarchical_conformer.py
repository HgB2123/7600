# autotune_hierarchical_model_wide_search.py
# 我们正处在东京时间2025年7月27日，星期日晚上。

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch import Tensor

from sklearn.metrics import accuracy_score
import optuna
from optuna.pruners import MedianPruner
from tqdm import tqdm
from einops import rearrange
import numpy as np
import os
from data.data_utils import EEGDataset

# ================================================================
# 1. 核心模块定义
# ================================================================

class MultiHeadAttention(nn.Module):
    """多头注意力模块"""

    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size, self.num_heads = emb_size, num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum("bhqd, bhkd -> bhqk", queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav ", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.projection(out)


class FeedForwardBlock(nn.Sequential):
    """前馈网络模块"""

    def __init__(self, emb_size: int, expansion: int = 4, drop_p: float = 0.5,
                 activation: nn.Module = nn.GELU):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            activation(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class _ResidualAdd(nn.Module):
    """残差连接模块"""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class _TransformerEncoderBlock(nn.Sequential):
    """Transformer编码器块"""

    def __init__(self, emb_size, num_heads, drop_p, forward_expansion=4):
        super().__init__(
            _ResidualAdd(nn.Sequential(nn.LayerNorm(emb_size), MultiHeadAttention(emb_size, num_heads, drop_p),
                                       nn.Dropout(drop_p))),
            _ResidualAdd(nn.Sequential(nn.LayerNorm(emb_size),
                                       FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=drop_p),
                                       nn.Dropout(drop_p)))
        )


# ================================================================
# 2. 新的分层模型定义 (HierarchicalConformer)
# ================================================================
class HierarchicalConformer(nn.Module):
    """
    分层Conformer模型，用于处理1D时域EEG数据。
    """

    def __init__(self, n_channels=24, n_classes=26, emb_size=128,
                 cnn_depth=2, cnn_kernel_size=32,
                 att_depth=4, att_heads=8, dropout_rate=0.5):
        super().__init__()

        cnn_layers = []
        current_channels = n_channels
        for i in range(cnn_depth):
            # 动态计算每层CNN的输出通道数，使其平滑地过渡到emb_size
            out_channels = int(emb_size / (2 ** (cnn_depth - 1 - i))) if cnn_depth > 1 else emb_size
            if out_channels == 0: out_channels = emb_size

            cnn_layers.append(
                nn.Sequential(
                    nn.Conv1d(current_channels, out_channels, kernel_size=cnn_kernel_size,
                              stride=cnn_kernel_size // 4, padding=cnn_kernel_size // 2),
                    nn.BatchNorm1d(out_channels),
                    nn.ELU(),
                )
            )
            current_channels = out_channels

        self.stroke_extractor = nn.Sequential(*cnn_layers, nn.AdaptiveAvgPool1d(output_size=32))  # 使用自适应池化来保证输出序列长度固定

        self.letter_synthesizer = nn.Sequential(
            *[_TransformerEncoderBlock(emb_size, att_heads, dropout_rate) for _ in range(att_depth)]
        )

        self.classification_head = nn.Sequential(
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes)
        )

    def forward(self, x):
        x = self.stroke_extractor(x)
        x = x.permute(0, 2, 1)
        x = self.letter_synthesizer(x)
        x = x.mean(dim=1)
        x = self.classification_head(x)
        return x


# ================================================================
# 3. 数据加载
# ================================================================
print("正在加载Kaggle数据集...")
try:
    train_dataset = torch.load('/kaggle/input/data-eeg/data/train_dataset.pth', weights_only=False)
    val_dataset = torch.load('/kaggle/input/data-eeg/data/val_dataset.pth', weights_only=False)
    num_classes = train_dataset.dataset.num_classes
    n_channels = 24
    n_times = 801
    print("数据集加载完毕。")
except Exception as e:
    print(f"错误：无法加载数据: {e}。")
    print("正在创建虚拟数据用于演示...")
    train_dataset = torch.utils.data.TensorDataset(torch.randn(400, 24, 801), torch.randint(0, 26, (400,)))
    val_dataset = torch.utils.data.TensorDataset(torch.randn(100, 24, 801), torch.randint(0, 26, (100,)))
    num_classes = 26
    n_channels = 24
    n_times = 801
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================================================================
# 4. 自动化调参框架
# ================================================================
class Args:
    n_trials = 200
    epochs_per_trial = 50


args = Args()


def objective(trial):
    # --- A. Optuna建议超参数 (使用您提供的更广范围) ---
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

    # 探索更复杂的模型
    emb_size = trial.suggest_categorical("emb_size", [64, 128, 192])
    att_depth = trial.suggest_int("att_depth", 2, 8)
    att_heads = trial.suggest_categorical("att_heads", [4, 8, 16])
    if emb_size % att_heads != 0:
        raise optuna.exceptions.TrialPruned()

    # CNN前端参数
    cnn_depth = trial.suggest_int("cnn_depth", 2, 8)
    cnn_kernel_size = trial.suggest_categorical("cnn_kernel_size", [16, 32, 64, 128])

    dropout_rate = trial.suggest_float("dropout_rate", 0.3, 0.7)

    # --- B. 构建和训练模型 ---
    model = HierarchicalConformer(
        n_channels=n_channels,
        n_classes=num_classes,
        emb_size=emb_size,
        att_depth=att_depth,
        att_heads=att_heads,
        cnn_depth=cnn_depth,
        cnn_kernel_size=cnn_kernel_size,
        dropout_rate=dropout_rate
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    best_val_acc = 0.0

    # --- C. 训练与验证循环 ---
    for epoch in range(args.epochs_per_trial):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                all_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = accuracy_score(all_labels, all_preds)
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_acc


# ================================================================
# 5. 主程序入口
# ================================================================
if __name__ == "__main__":
    pruner = optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=15, interval_steps=2)
    study = optuna.create_study(direction="maximize", pruner=pruner)

    print(f"开始为 HierarchicalConformer 模型进行【广泛探索性】调参，总共将进行 {args.n_trials} 次试验...")

    pbar = tqdm(range(args.n_trials), desc="自动化调参进度")
    for i in pbar:
        try:
            study.optimize(objective, n_trials=1)
            pbar.set_postfix(best_accuracy=study.best_value)
        except optuna.exceptions.TrialPruned:
            pbar.set_postfix(status="Pruned")
        except Exception as e:
            print(f"试验 {i} 失败，错误: {e}")
            continue

    print("\n" + "=" * 50)
    print("自动化调参完成！")

    pruned_trials = study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
    print(f"总试验次数: {len(study.trials)}")
    print(f"  - 已完成: {len(complete_trials)}")
    print(f"  - 已剪枝: {len(pruned_trials)}")

    print("\n--- 最佳试验结果 ---")
    if study.best_trial:
        trial = study.best_trial
        print(f"  -> 最佳验证集准确率: {trial.value:.4f}")
        print("  -> 最佳超参数组合:")
        for key, value in trial.params.items():
            print(f"    - {key}: {value}")
    else:
        print("未能成功完成任何试验。")
    print("=" * 50)