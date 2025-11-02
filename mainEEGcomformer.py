# mainEEGcomformer.py (精细化调参版)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import optuna
from optuna.pruners import MedianPruner
from tqdm import tqdm

# 导入braindecode库的模型
from braindecode.models import EEGConformer
from data.data_utils import EEGDataset

# --- 数据加载部分 ---
# 使用您指定的Kaggle路径
print("正在加载Kaggle数据集...")
try:
    train_dataset = torch.load('/kaggle/input/data-eeg/data/train_dataset.pth', weights_only=False)
    val_dataset = torch.load('/kaggle/input/data-eeg/data/val_dataset.pth', weights_only=False)
    num_classes = train_dataset.dataset.num_classes
    train_dataset.dataset.X = train_dataset.dataset.X[:, :, 100:300]
    val_dataset.dataset.X = val_dataset.dataset.X[:, :, 100:300]
    n_channels = 24
    n_times = 200
    print("数据集加载完毕。")
except FileNotFoundError:
    print("错误：无法在指定路径找到数据文件。请确保您的Kaggle Notebook已正确挂载了'data-eeg'数据集。")
    # 为了让代码在本地也能运行，创建一个虚拟数据集
    print("正在创建虚拟数据用于演示...")
    train_dataset = torch.utils.data.TensorDataset(torch.randn(400, 24, 801), torch.randint(0, 26, (400,)))
    val_dataset = torch.utils.data.TensorDataset(torch.randn(100, 24, 801), torch.randint(0, 26, (100,)))
    num_classes = 26
    n_channels = 24
    n_times = 801

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 1. 参数解析 ---
class Args:
    n_trials = 100
    # MODIFIED: 增加每个试验的Epoch数，以获得更可靠的评估
    epochs_per_trial = 50


args = Args()


# --- 2. 目标函数 ---
def objective(trial):
    """
    Optuna的目标函数 - 使用更精细、更聚焦的搜索空间
    """
    # --- A. Optuna建议超参数 (MODIFIED) ---

    # 1. 学习率: 聚焦在更有希望的 [3e-4, 9e-4] 区间
    lr = trial.suggest_float("lr", 3e-4, 9e-4, log=True)

    # 2. 权重衰减: 聚焦在 [1e-4, 1e-3] 区间，鼓励强正则化
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-3, log=True)

    # 3. 模型架构: 大幅收紧范围，专注于“浅而宽”的模型
    n_filters_time = trial.suggest_categorical("n_filters_time", [64, 80])
    att_heads = trial.suggest_categorical("att_heads", [4, 8, 16])
    if n_filters_time % att_heads != 0:
        raise optuna.exceptions.TrialPruned()
    # 关键修改：只搜索3到6层的深度
    att_depth = trial.suggest_int("att_depth", 3, 6)

    # 4. 正则化: 保持合理的探索范围
    att_drop_prob = trial.suggest_float("att_drop_prob", 0.3, 0.7)
    label_smoothing = trial.suggest_float("label_smoothing", 0.05, 0.2)

    # --- B. 构建和训练模型 ---
    model = EEGConformer(
        n_chans=n_channels,
        n_outputs=num_classes,
        n_times=n_times,
        n_filters_time=n_filters_time,
        att_depth=att_depth,
        att_heads=att_heads,
        att_drop_prob=att_drop_prob,
        final_fc_length='auto'
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    best_val_acc = 0.0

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


# --- 3. 主程序入口 ---
if __name__ == "__main__":
    # MODIFIED: 优化剪枝器，让它在前10次试验中收集数据，之后再开始剪枝
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5, interval_steps=1)
    study = optuna.create_study(direction="maximize", pruner=pruner)

    print(f"开始【精细化】自动化调参，总共将进行 {args.n_trials} 次试验...")

    pbar = tqdm(range(args.n_trials), desc="自动化调参进度")
    for i in pbar:
        try:
            study.optimize(objective, n_trials=1)
            pbar.set_postfix(best_accuracy=study.best_value)
        except optuna.exceptions.TrialPruned:
            # 这是一个正常的剪枝流程，可以不做任何事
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