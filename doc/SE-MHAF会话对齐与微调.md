# SE-MHAF 会话对齐与微调

| 答辩页结果 | 同流程 FBCNet | SE-MHAF | 提升（百分点） | 双侧配对检验 |
| --- | ---: | ---: | ---: | ---: |
| BCIC 2a 四分类，9 人、2,368 个留出试次 | 75.10% | 76.16% | 1.06 | 0.25 |
| BCIC 2b 左右手二分类，9 人、2,241 个留出试次 | 78.60% | 82.71% | 4.11 | 0.03125 |
| 本地 16 通道左右手二分类，3 人、69 个留出试次 | 48.88% | 57.64% | 8.76 | 0.25 |

公开数据按受试者等权平均准确率。本地先按受试者计算左右手识别率的均值，再对三人取平均。表中的检验使用受试者配对精确符号翻转法。BCIC 2b 的结果为探索性统计结果。六层模型逐人训练 1,000 轮的结果另见[公开数据复现实验](SE-MHAF复现实验.md)。

## BCIC 2a 的离线会话对齐

1. 在每个频带和时间窗内，为每条试次计算通道间协方差，并将协方差转换到训练会话 T 的参考空间。[协方差特征](../scripts/semhaf_experiments/multitime_public.py#L35)
2. 计算整批无标签测试会话 E 与 T 的平均特征差，从 E 的各条试次特征中减去这个偏移的 50% 或 100%。对齐强度由 T 的验证部分选定。对齐后按特征相似度拟合分类输出，高置信 E 试次可以提供伪标签，E 的真实标签用于最终计分。去掉每条试次自身的伪标签后计算该条预测，仍可利用同会话其他试次的信息。[会话对齐](../scripts/semhaf_experiments/session_centering.py#L21) · [伪标签校准](../scripts/semhaf_experiments/self_training.py#L42)
3. 从跨受试者训练权重出发，用当前受试者的 T 标签做个人微调。T 验证从第 2、5、10 轮和不同融合权重中选择，并决定是否将微调模型的预测与离线对齐结果融合。离线对齐后的 SE-MHAF 为 75.81%，选择性融合后为 76.16%。9 人中只有 A01 的 SE-MHAF 选中融合。FBCNet 接受相同的训练、对齐和选择流程，最终为 75.10%。[微调训练](../scripts/semhaf_experiments/neural_session_tuning.py#L54) · [融合选择](../scripts/semhaf_experiments/neural_session_tuning.py#L102) · [对齐及微调结果](../outputs/ablations/semhaf_adaptation/)

## BCIC 2b 的跨受试者预训练与微调

先根据每位受试者的 T 拟合试次计算白化矩阵，降低通道间的相关性，再做滤波和标准化。合并处理后的 T 拟合试次训练共享模型，再按受试者微调。另有一条由该受试者的归档模型微调得到的预测分支。两条分支的权重由该受试者的 T 验证集选定，E 直接应用保存的变换和权重。SE-MHAF 与 FBCNet 采用同一套步骤。[白化](../scripts/semhaf_experiments/pool_public.py#L72) · [共享训练与个体微调](../scripts/semhaf_experiments/pool_public.py#L149) · [结果复算](../outputs/ablations/semhaf_adaptation/bcic2b_pooled_verified.json)

## 本地 16 通道的首组校准

输入沿用公开预训练模型的 16 路电极顺序。当天第一组带标签试次用于拟合分类头，其余组留出。分类头使用原电极排列和左右镜像排列的特征差，并用左右交换对应的标签训练。推理时平均原时间窗与前后各平移 300 毫秒的预测。SE-MHAF 和同流程 FBCNet 分别答对 38 和 33 个试次。用于迷宫控制的个人模型训练入口见[十六通道真机流程](SE_MHAF_LIVE.md)。[首组校准](../scripts/semhaf_experiments/first_block_reflection.py#L74) · [时间窗平均](../scripts/semhaf_experiments/window_averaging.py#L165) · [本地汇总](../outputs/ablations/semhaf_adaptation/lk16_summary.json)

## 运行顺序

在仓库根目录运行。先生成包含 `raw_x` 和 `artifact` 的 `data/processed/` 文件。公开训练使用 CUDA。复用已有权重时，将每个数据集的 FBCNet、SE-MHAF V2 和 Final 权重放在 `outputs/checkpoints/<dataset>/<model>/`。从初始模型开始复跑时，使用下列命令生成权重。[2a 数据准备](BCIC2a预处理与三模型实现说明.md) · [2b 数据准备](BCIC2b预处理与适配说明.md)

```powershell
$env:PYTHONPATH = 'src'
$python = '.\.venv\Scripts\python.exe'
$experiment = 'scripts/semhaf_experiments'
foreach ($dataset in @('bcic2a', 'bcic2b')) {
    $initialModels = "outputs/${dataset}_adaptation_initial.json"
    & $python scripts/benchmark_models.py --dataset $dataset --models fbcnet,se_mhaf_conformer_v2 --output $initialModels
    if ($LASTEXITCODE -ne 0) { throw "Initial training failed for $dataset" }
    $finalOptions = if ($dataset -eq 'bcic2a') { @('--logvar-only') } else { @('--v2', $initialModels) }
    & $python scripts/benchmark_final_model.py --dataset $dataset --baseline $initialModels @finalOptions --output "outputs/${dataset}_adaptation_final.json"
    if ($LASTEXITCODE -ne 0) { throw "Final training failed for $dataset" }
}
```

```powershell
foreach ($dataset in @('bcic2a', 'bcic2b')) {
    foreach ($model in @('semhaf', 'fbcnet')) {
        & $python "$experiment/tune_public.py" $dataset --model $model
        if ($LASTEXITCODE -ne 0) { throw "Individual fine-tuning failed for $dataset $model" }
        & $python "$experiment/pool_public.py" $dataset --model $model
        if ($LASTEXITCODE -ne 0) { throw "Pooled training failed for $dataset $model" }
    }
}
& $python "$experiment/public_ensemble.py" bcic2a
& $python "$experiment/session_centering.py"
& $python "$experiment/neural_session_tuning.py"
& $python "$experiment/evaluate_pooled.py" bcic2b
```

生成的检查点和逐试次结果写入 `outputs/semhaf_20261207/`。有原实验的检查点和输出时，可直接运行以下复算命令。

```powershell
& $python "$experiment/session_centering.py" --verify
& $python "$experiment/neural_session_tuning.py" --verify
& $python "$experiment/evaluate_pooled.py" bcic2b
```

本地实验读取 `data/recordings/` 中的原评估录制以及 `outputs/pretrained/lk_semhaf16.pt`。下列命令按顺序拟合和复算分类头。仓库中的本地结果文件包含三位受试者的汇总统计。[16 通道公开预训练入口](SE_MHAF_LIVE.md#公开预训练与预处理)

```powershell
& $python "$experiment/same_day_calibration.py"
& $python "$experiment/first_block_reflection.py"
& $python "$experiment/window_averaging.py" personal
& $python "$experiment/first_block_reflection.py" --verify
& $python "$experiment/window_averaging.py" personal --verify
```
