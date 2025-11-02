# dssm_eeg_trainer_kaggle_final_fix.py
# 我们正处在东京时间2025年7月28日，星期一下午。
# (修复了VRNN的循环结构，从根本上解决数值不稳定问题)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Subset
from tqdm import tqdm
import numpy as np
import os
from einops import rearrange

# 尝试导入用户的自定义Dataset类
try:
    from data.data_utils import EEGDataset
except ImportError:
    class EEGDataset:
        pass


# ================================================================
# 1. 深度状态空间模型 (DSSM/VRNN) 定义 (已重构)
# ================================================================

class Encoder(nn.Module):
    """推断网络：(MLP) 从x_t和h_{t-1}推断z_t的后验"""

    def __init__(self, x_dim, h_dim, z_dim):
        super().__init__()
        self.fc1 = nn.Linear(x_dim + h_dim, h_dim)
        self.fc_mean = nn.Linear(h_dim, z_dim)
        self.fc_log_var = nn.Linear(h_dim, z_dim)

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=1)
        hidden = F.relu(self.fc1(combined))
        return self.fc_mean(hidden), self.fc_log_var(hidden)


class Decoder(nn.Module):
    """发射网络：(MLP) 从z_t和h_t生成x'_t"""

    def __init__(self, z_dim, h_dim, x_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim + h_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, x_dim)
        )

    def forward(self, z, h):
        return self.fc(torch.cat([z, h], dim=1))


class Prior(nn.Module):
    """先验网络：(MLP) 从h_{t-1}预测z_t的先验"""

    def __init__(self, h_dim, z_dim):
        super().__init__()
        self.fc_mean = nn.Linear(h_dim, z_dim)
        self.fc_log_var = nn.Linear(h_dim, z_dim)

    def forward(self, h):
        return self.fc_mean(h), self.fc_log_var(h)


class VRNN(nn.Module):
    """组合的变分循环神经网络模型 (已重构)"""

    def __init__(self, x_dim, h_dim, z_dim):
        super().__init__()
        self.x_dim, self.h_dim, self.z_dim = x_dim, h_dim, z_dim

        self.encoder = Encoder(x_dim, h_dim, z_dim)
        self.decoder = Decoder(z_dim, h_dim, x_dim)
        self.prior = Prior(h_dim, z_dim)
        self.main_rnn = nn.GRUCell(x_dim + z_dim, h_dim)

    def reparameterize(self, mean, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        h = torch.zeros(batch_size, self.h_dim, device=x.device)

        kld_loss = 0
        recon_loss = 0

        # [FIXED] 实现真正的循环更新
        for t in range(seq_len):
            x_t = x[:, t, :]

            prior_mean, prior_log_var = self.prior(h)
            post_mean, post_log_var = self.encoder(x_t, h)

            z = self.reparameterize(post_mean, post_log_var)
            x_recon = self.decoder(z, h)

            h = self.main_rnn(torch.cat([x_t, z], dim=1), h)

            prior_var = torch.exp(prior_log_var)
            post_var = torch.exp(post_log_var)

            kld_loss += -0.5 * torch.sum(1 + post_log_var - prior_log_var - \
                                         (post_mean - prior_mean).pow(2) / (prior_var + 1e-8) - \
                                         post_var / (prior_var + 1e-8))

            recon_loss += F.mse_loss(x_recon, x_t, reduction='sum')

        return kld_loss, recon_loss


# ================================================================
# 2. 训练配置
# ================================================================
class Config:
    data_path = '/kaggle/input/data-eeg/data/train_dataset.pth'
    epochs = 100
    lr = 1e-3
    batch_size = 32
    x_dim = 24
    h_dim = 128
    z_dim = 64
    kl_anneal_epochs = 50
    output_weights_path = '/kaggle/working/dssm_eeg_generator_final_fixed.pth'


# ================================================================
# 3. 主训练函数
# ================================================================
def main(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    try:
        train_subset_loaded = torch.load(config.data_path, weights_only=False)
        print("数据集加载完毕。")
    except Exception as e:
        print(f"错误: 无法加载数据: {e}。")
        return

    print("正在进行数据标准化...")
    full_dataset_obj = train_subset_loaded.dataset
    train_indices = train_subset_loaded.indices
    train_data_tensor = full_dataset_obj.X[train_indices]
    mean = train_data_tensor.mean(axis=(0, 2), keepdims=True)
    std = train_data_tensor.std(axis=(0, 2), keepdims=True)
    normalized_data_X = (train_data_tensor - mean) / (std + 1e-8)
    print("数据标准化完成。")

    dataset = TensorDataset(normalized_data_X)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=2)

    model = VRNN(config.x_dim, config.h_dim, config.z_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr)

    print("=" * 60 + "\n开始训练DSSM模型 (应用KL退火)...\n" + "=" * 60)
    for epoch in range(config.epochs):
        model.train()
        total_kld_loss = 0
        total_recon_loss = 0

        beta = min(1.0, epoch / config.kl_anneal_epochs)

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.epochs} (beta={beta:.2f})")
        for (batch_x,) in pbar:
            # 维度调整: (batch, features, time) -> (batch, time, features)
            batch_x = batch_x.permute(0, 2, 1).to(device)

            optimizer.zero_grad()
            kld_loss, recon_loss = model(batch_x)

            loss = (beta * kld_loss) + recon_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_kld_loss += kld_loss.item()
            total_recon_loss += recon_loss.item()
            pbar.set_postfix(KLD=f"{kld_loss.item() / batch_x.size(0):.2f}",
                             Recon=f"{recon_loss.item() / batch_x.size(0):.2f}")

        avg_kld = total_kld_loss / len(dataset)
        avg_recon = total_recon_loss / len(dataset)
        print(f"Epoch {epoch + 1} 完成 | 平均KLD损失: {avg_kld:.4f} | 平均重构损失: {avg_recon:.4f}")

    print("\n训练完成！正在保存模型权重...")
    torch.save(model.state_dict(), config.output_weights_path)
    print(f"模型权重已成功保存至: {config.output_weights_path}")


# ================================================================
# 4. 主程序入口
# ================================================================
if __name__ == '__main__':
    config = Config()
    main(config)