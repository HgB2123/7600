```bash
conda env create -f environment.yml
conda activate env-7600

pip install braindecode==0.8.1 optuna==3.6.1 optuna-integration==3.6.0 einops tqdm --quiet

```



--- 最佳试验结果 ---
-> 最佳验证集准确率: 0.1769
-> 最佳超参数组合:

- lr: 0.0004654390963181172
- weight_decay: 0.0008759259230935649
- n_filters_time: 64
- att_heads: 16
- att_depth: 3
- att_drop_prob: 0.37364441384997493
- label_smoothing: 0.17523531329957703



| --- 最佳试验结果 ---                  |
| ------------------------------------- |
| -> 最佳验证集准确率: 0.1821           |
| -> 最佳超参数组合:                    |
| - lr: 0.0004513033796261144           |
| - weight_decay: 0.0008358915345265004 |
| - att_drop_prob: 0.469548391750681    |
| - label_smoothing: 0.1290189429361811 |
