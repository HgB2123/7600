# mainEEGcomformer.py (最终修复与完整版)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import optuna
from optuna.pruners import MedianPruner
from tqdm import tqdm

# 关键：直接从braindecode库导入官方模型
from braindecode.models import EEGConformer

# 关键：导入自定义的Dataset类，以确保torch.load可以正确反序列化
from data.data_utils import EEGDataset # 如果您的目录结构是这样
# 如果data_utils.py和主脚本在同一目录，可以这样写:
# from data_utils import EEGDataset

# --- 数据加载部分 ---
# 使用您指定的Kaggle路径
print("正在加载Kaggle数据集...")
try:
    # 假设您的 data_utils.py 在 data 文件夹下，如果不在，请调整
    from data.data_utils import EEGDataset

    train_dataset = torch.load('/kaggle/input/data-eeg/data/train_dataset.pth', weights_only=False)
    val_dataset = torch.load('/kaggle/input/data-eeg/data/val_dataset.pth', weights_only=False)
    num_classes = train_dataset.dataset.num_classes
    n_channels = 24
    n_times = 801
    print("数据集加载完毕。")
except FileNotFoundError:
    print("错误：无法在指定路径找到数据文件。请确保您的Kaggle Notebook已正确挂载了'data-eeg'数据集。")
    print("正在创建虚拟数据用于演示...")
    train_dataset = torch.utils.data.TensorDataset(torch.randn(400, 24, 801), torch.randint(0, 26, (400,)))
    val_dataset = torch.utils.data.TensorDataset(torch.randn(100, 24, 801), torch.randint(0, 26, (100,)))
    num_classes = 26
    n_channels = 24
    n_times = 801
except ImportError:
    print("错误: 无法导入 EEGDataset。请确保 data/data_utils.py 文件存在且路径正确。")
    print("若要继续（仅用于代码结构演示），将使用虚拟数据。")
    train_dataset = torch.utils.data.TensorDataset(torch.randn(400, 24, 801), torch.randint(0, 26, (400,)))
    val_dataset = torch.utils.data.TensorDataset(torch.randn(100, 24, 801), torch.randint(0, 26, (100,)))
    num_classes = 26
    n_channels = 24
    n_times = 801

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 1. 参数解析 ---
class Args:
    n_trials = 50
    epochs_per_trial = 80


args = Args()


# --- 2. 目标函数 ---
def objective(trial):
    # --- A. Optuna建议超参数 ---
    lr = trial.suggest_float("lr", 2e-4, 6e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 5e-4, 1e-3, log=True)
    att_drop_prob = trial.suggest_float("att_drop_prob", 0.3, 0.5)
    label_smoothing = trial.suggest_float("label_smoothing", 0.1, 0.2)

    # --- B. 构建模型 (使用固定的最佳架构) ---
    model = EEGConformer(
        n_chans=n_channels,
        n_outputs=num_classes,
        n_times=n_times,
        n_filters_time=64,
        att_depth=3,
        att_heads=16,  # 64 % 16 == 0
        att_drop_prob=att_drop_prob,
        final_fc_length='auto'
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    best_val_acc = 0.0

    # --- C. 完整的训练与验证循环 ---
    for epoch in range(args.epochs_per_trial):
        model.train()
        # 训练循环
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # 验证循环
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

        # 向Optuna报告中间结果
        trial.report(val_acc, epoch)
        # 检查是否应该被剪枝
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_acc


# --- 3. 主程序入口 ---
if __name__ == "__main__":
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=10, interval_steps=1)
    study = optuna.create_study(direction="maximize", pruner=pruner)

    print(f"开始【最终精调】自动化搜索，总共将进行 {args.n_trials} 次试验...")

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

    # --- 4. 打印最佳结果 ---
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