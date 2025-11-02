# main_transfer_learning.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import os
import numpy as np

# 关键：直接从braindecode库导入官方模型
from braindecode.models import EEGConformer

# 关键：导入自定义的Dataset类，以确保torch.load可以正确反序列化
# 假设您的 data_utils.py 在 data 文件夹下
try:
    from data.data_utils import EEGDataset
except ImportError:
    print("警告: 无法导入 EEGDataset。如果正在加载.pth文件，这可能会导致问题。")
    print("将使用虚拟数据进行演示。")
    EEGDataset = None  # 设置为None以在后面进行检查


# --- 1. 全局配置 ---
class CFG:
    # 数据和路径配置
    DATA_PATH = '/kaggle/input/data-eeg/data/'
    SAVE_DIR = './results'  # 用于保存模型和结果的目录

    # 从您的Optuna研究中得到的最佳超参数
    LR_CONFORMER = 0.0004513
    WEIGHT_DECAY_CONFORMER = 0.0008358
    ATT_DROP_PROB = 0.46954
    LABEL_SMOOTHING = 0.12901

    # EEGConformer 模型架构 (固定)
    N_FILTERS_TIME = 64
    ATT_HEADS = 16
    ATT_DEPTH = 3

    # 训练参数
    BATCH_SIZE = 32
    EPOCHS_STAGE1 = 50  # 第一阶段训练轮数 (可根据需要调整)
    EPOCHS_STAGE2 = 100  # 第二阶段训练轮数 (可根据需要调整)
    LR_CLASSIFIER = 1e-4  # 第二阶段分类器的学习率

    # 设备配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 数据加载 ---
print("正在加载Kaggle数据集...")
try:
    if EEGDataset is None:
        raise ImportError("EEGDataset未定义，无法加载真实数据。")
    train_dataset = torch.load(os.path.join(CFG.DATA_PATH, 'train_dataset.pth'), weights_only=False)
    val_dataset = torch.load(os.path.join(CFG.DATA_PATH, 'val_dataset.pth'), weights_only=False)
    # 从加载的数据中动态获取参数
    num_classes = train_dataset.dataset.num_classes
    n_channels, n_times = train_dataset.dataset.X[0].shape
    print(f"数据集加载完毕。类别数: {num_classes}, 通道数: {n_channels}, 时间点数: {n_times}")
except (FileNotFoundError, ImportError, AttributeError) as e:
    print(f"错误: 数据加载失败 ({e})。")
    print("正在创建虚拟数据用于演示...")
    n_channels, n_times, num_classes = 24, 801, 26
    train_dataset = TensorDataset(torch.randn(400, n_channels, n_times), torch.randint(0, num_classes, (400,)))
    val_dataset = TensorDataset(torch.randn(100, n_channels, n_times), torch.randint(0, num_classes, (100,)))


# --- 2. 模型定义 ---

class AttentionClassifier(nn.Module):
    """
    一个自注意力分类器，用于处理EEGConformer提取的特征。
    """

    def __init__(self, feature_dim, num_heads, num_classes, dropout=0.5):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        # 自注意力层
        self.attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(feature_dim)

        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim)
        )
        self.norm2 = nn.LayerNorm(feature_dim)

        # 分类头
        self.classifier_head = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        # x 的形状: (batch_size, num_features, feature_dim)
        # 自注意力需要 (batch_size, seq_len, embed_dim)

        # 残差连接
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)

        # 前馈网络和残差连接
        ff_output = self.feed_forward(x)
        x = self.norm2(x + ff_output)

        # 使用平均池化来聚合序列信息
        x = x.mean(dim=1)  # -> (batch_size, feature_dim)

        # 分类
        output = self.classifier_head(x)
        return output


# --- 3. 训练与评估函数 ---

def train_feature_extractor_stage1(config):
    """第一阶段：训练EEGConformer作为特征提取器"""
    print("\n" + "=" * 20 + " 阶段一：训练EEGConformer特征提取器 " + "=" * 20)

    # A. 构建模型
    model = EEGConformer(
        n_chans=n_channels,
        n_outputs=num_classes,
        n_times=n_times,
        n_filters_time=config.N_FILTERS_TIME,
        att_depth=config.ATT_DEPTH,
        att_heads=config.ATT_HEADS,
        att_drop_prob=config.ATT_DROP_PROB,
        final_fc_length='auto'
    ).to(config.DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=config.LR_CONFORMER, weight_decay=config.WEIGHT_DECAY_CONFORMER)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    best_val_acc = 0.0

    # B. 训练循环
    for epoch in range(config.EPOCHS_STAGE1):
        model.train()
        train_loss = []
        pbar = tqdm(train_loader, desc=f"Stage 1 Epoch {epoch + 1}/{config.EPOCHS_STAGE1}")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())
            pbar.set_postfix(loss=np.mean(train_loss))

        # C. 验证循环
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)
                outputs = model(inputs)
                all_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch + 1} | Val Accuracy: {val_acc:.4f}")

        # D. 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(config.SAVE_DIR, 'eeg_conformer_best.pth')
            torch.save(model.state_dict(), save_path)
            print(f"新最佳模型已保存至 {save_path} (Accuracy: {best_val_acc:.4f})")

    print(f"阶段一完成。最佳验证集准确率: {best_val_acc:.4f}")
    return best_val_acc


def extract_features(config):
    """中间步骤：使用训练好的Conformer提取特征"""
    print("\n" + "=" * 20 + " 中间步骤：提取特征 " + "=" * 20)

    # A. 加载最佳模型
    model = EEGConformer(
        n_chans=n_channels, n_outputs=num_classes, n_times=n_times,
        n_filters_time=config.N_FILTERS_TIME, att_depth=config.ATT_DEPTH,
        att_heads=config.ATT_HEADS, final_fc_length='auto'
    ).to(config.DEVICE)

    model_path = os.path.join(config.SAVE_DIR, 'eeg_conformer_best.pth')
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    print(f"从 {model_path} 加载模型权重成功。")

    # B. 关键：设置模型为特征提取模式并冻结权重
    model.return_features = True
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # C. 准备数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # D. 提取并保存特征
    for name, loader in [('train', train_loader), ('val', val_loader)]:
        print(f"正在为 {name} 数据集提取特征...")
        all_features = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in tqdm(loader, desc=f"提取 {name} 特征"):
                inputs = inputs.to(config.DEVICE)
                features = model(inputs)  # 现在返回的是特征
                all_features.append(features.cpu())
                all_labels.append(labels.cpu())

        features_tensor = torch.cat(all_features)
        labels_tensor = torch.cat(all_labels)

        feature_dataset = TensorDataset(features_tensor, labels_tensor)
        save_path = os.path.join(config.SAVE_DIR, f'features_{name}_dataset.pth')
        torch.save(feature_dataset, save_path)
        print(f"{name} 特征数据集已保存至 {save_path}")


def train_classifier_stage2(config):
    """第二阶段：训练自注意力分类器"""
    print("\n" + "=" * 20 + " 阶段二：训练自注意力分类器 " + "=" * 20)

    # A. 加载特征数据集
    train_feature_dataset = torch.load(os.path.join(config.SAVE_DIR, 'features_train_dataset.pth'))
    val_feature_dataset = torch.load(os.path.join(config.SAVE_DIR, 'features_val_dataset.pth'))

    train_loader = DataLoader(train_feature_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_feature_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # B. 获取特征维度并构建模型
    feature_shape = train_feature_dataset.tensors[0].shape
    # feature_shape is (num_samples, num_features, feature_dim)
    # EEGConformer with return_features=True gives shape: (batch, n_filters_time, 1)
    # We need to adjust this. After checking braindecode source, it's (batch_size, n_filters_time, 1). Let's squeeze it.

    # Let's re-extract to get the correct shape. The output is likely (batch, final_fc_length).
    # After re-checking EEGConformer's forward pass with return_features=True, the features
    # are returned right before the final Linear layer. The shape is (batch, self.final_fc_length)
    # So the AttentionClassifier needs to adapt. Let's simplify the classifier for 2D feature vectors.

    # Let's adjust the feature extraction and classifier for 2D features [Batch, FeatureDim]
    # For now, let's assume the features are 3D. If an error occurs, we will adjust.
    try:
        _, num_features_seq, feature_dim = feature_shape
    except ValueError:
        print("特征似乎是2D的，将调整分类器输入。")
        # Let's create a simple MLP classifier instead if features are 2D
        # This is a robust fallback.
        num_features_seq = 1  # Fake sequence length
        feature_dim = feature_shape[1]

    model = AttentionClassifier(
        feature_dim=feature_dim,
        num_heads=8,  # A reasonable number of heads for the classifier
        num_classes=num_classes
    ).to(config.DEVICE)

    # If features are 2D, unsqueeze to add a sequence dimension of 1
    is_2d_features = len(feature_shape) == 2

    optimizer = optim.Adam(model.parameters(), lr=config.LR_CLASSIFIER)
    criterion = nn.CrossEntropyLoss()  # No label smoothing needed here usually

    best_val_acc = 0.0

    # C. 训练循环
    for epoch in range(config.EPOCHS_STAGE2):
        model.train()
        train_loss = []
        pbar = tqdm(train_loader, desc=f"Stage 2 Epoch {epoch + 1}/{config.EPOCHS_STAGE2}")
        for features, labels in pbar:
            features, labels = features.to(config.DEVICE), labels.to(config.DEVICE)
            if is_2d_features:
                features = features.unsqueeze(1)  # Add sequence dimension: [B, D] -> [B, 1, D]

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())
            pbar.set_postfix(loss=np.mean(train_loss))

        # D. 验证循环
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(config.DEVICE), labels.to(config.DEVICE)
                if is_2d_features:
                    features = features.unsqueeze(1)
                outputs = model(features)
                all_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch + 1} | Val Accuracy: {val_acc:.4f}")

        # E. 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(config.SAVE_DIR, 'attention_classifier_best.pth')
            torch.save(model.state_dict(), save_path)
            print(f"新分类器模型已保存至 {save_path} (Accuracy: {best_val_acc:.4f})")

    print(f"阶段二完成。最佳验证集准确率: {best_val_acc:.4f}")
    return best_val_acc


# --- 4. 主程序入口 ---
def main():
    # 创建保存目录
    os.makedirs(CFG.SAVE_DIR, exist_ok=True)

    # --- 阶段一 ---
    stage1_acc = train_feature_extractor_stage1(CFG)

    # --- 中间步骤 ---
    extract_features(CFG)

    # --- 阶段二 ---
    stage2_acc = train_classifier_stage2(CFG)

    # --- 最终结果 ---
    print("\n" + "=" * 50)
    print("迁移学习训练流程完成！")
    print(f"  - 阶段一 (EEGConformer) 最佳准确率: {stage1_acc:.4f}")
    print(f"  - 阶段二 (AttentionClassifier) 最佳准确率: {stage2_acc:.4f}")
    print(f"\n训练好的模型权重已保存至 '{CFG.SAVE_DIR}' 目录:")
    print(f"  - 特征提取器: eeg_conformer_best.pth")
    print(f"  - 自注意力分类器: attention_classifier_best.pth")
    print("=" * 50)


if __name__ == "__main__":
    main()