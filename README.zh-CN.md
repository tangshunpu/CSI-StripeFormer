# CSI-StripeFormer 独立复现

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue)](LICENSE)

[English](README.md) · [原文](https://www.chenhuangxun.com/files/infocom23-csistripeformer.pdf) · [完整分数](results.csv) · [模型权重](weights/) · [COST2100 Fixed](https://github.com/tangshunpu/COST2100_Outdoor/blob/main/README.zh-CN.md)

我们用 PyTorch 独立复现了 CSI-StripeFormer，公开训练、微调、评估代码和六份按验证集选出的模型权重。下表所有复现实验均可直接加载权重复核。

## 原版 COST2100

测试集 NMSE 单位为 dB，越低越好。原文数值取自 [Hu 等人，INFOCOM 2023，表 I 的 Ours 行](https://www.chenhuangxun.com/files/infocom23-csistripeformer.pdf#page=8)。差值为复现减原文。每个设置独立训练 1,000 轮，随机种子为 42。

| 场景 | 反馈比例 | 反馈实数个数 | 原文 | 我们的复现 | 差值 (dB) | 入选轮次 |
|---|---:|---:|---:|---:|---:|---:|
| Indoor | 1/4 | 512 | −26.24 | [−21.144](weights/original-in-cr4.pt) | +5.096 | 635 |
| Indoor | 1/16 | 128 | −16.80 | [−16.988](weights/original-in-cr16.pt) | −0.188 | 635 |
| Outdoor | 1/4 | 512 | −22.50 | [−23.084](weights/original-out-cr4.pt) | −0.584 | 975 |
| Outdoor | 1/16 | 128 | −18.86 | [−20.318](weights/original-out-cr16.pt) | −1.458 | 995 |

复现与原文的差距在 Indoor 1/4 最大，NMSE 高出 **5.096 dB**。原文还报告了 1/8、1/32 和 1/64，Indoor / Outdoor 分别为 −22.29 / −20.35、−12.48 / −16.86 和 −9.37 / −14.89 dB。我们没有复现这三个比例。

## COST2100 Fixed

我们将[本次使用的原版 Outdoor 文件](https://github.com/tangshunpu/COST2100_Outdoor/blob/main/metadata/original.sha256)中的 `HT` 转为 float32，逐行计算 SHA-256。[查重结果](https://github.com/tangshunpu/COST2100_Outdoor/blob/main/README.zh-CN.md)显示，3 万条验证样本和 2 万条测试样本全部出现在训练集中。该结论针对我们检查的公开数据文件，无法据此确认原论文作者使用的具体文件。

修正版保留原版 Indoor，重新仿真生成 15 万条 Outdoor 样本，训练、验证和测试集互不重叠。**零样本**直接使用上表的原版 Outdoor 权重。**FT100** 从同一份权重出发，在修正版训练集上按每个候选学习率微调 100 轮，根据修正版验证集最低 NMSE 选择学习率和轮次。

| Outdoor | 原版 | 修正版零样本 | 修正版 FT100 | 入选轮次 | 微调相对零样本的增益 |
|---|---:|---:|---:|---:|---:|
| 1/4 | −23.084 | −4.470 | [−12.209](weights/ft100-out-cr4.pt) | 85 | 7.739 dB |
| 1/16 | −20.318 | −2.258 | [−5.128](weights/ft100-out-cr16.pt) | 45 | 2.870 dB |

固定权重，只换测试集，1/4 和 1/16 的 NMSE 分别升高 **18.615 dB** 和 **18.060 dB**。差值均在四舍五入前计算。重新仿真也可能改变信道分布，因此无法把全部差距归因于样本重复。

## 复核分数

使用 Python 3.10 或更高版本，按硬件选择合适的 PyTorch 版本。我们在 Python 3.12、PyTorch 2.11、NumPy 1.26 和 SciPy 1.17 下复核了权重。脚本优先使用 CUDA。

```bash
git clone https://github.com/tangshunpu/CSI-StripeFormer.git
cd CSI-StripeFormer
python -m pip install -r requirements.txt
sha256sum -c weights/SHA256SUMS
python -m unittest discover -s tests
```

从 [CsiNet](https://github.com/sydney222/Python_CsiNet#step2-data-preparation) 下载原版数据放入 `COST2100/`，从 [COST2100 Fixed](https://github.com/tangshunpu/COST2100_Outdoor#downloads) 下载修正版，解压到 `COST2100-Fixed/`。如果只下载了修正版 Outdoor，将修正版目录换成 `cost2100-calibrated-ft/data/`。路径应直接指向存放 MAT 文件的目录。

```bash
# 复核全部八组结果，也可以只指定 --original 或 --fixed
python evaluate.py --original COST2100 --fixed COST2100-Fixed

# 单独评估一份权重，场景和反馈比例从权重文件读取
python evaluate.py --data COST2100-Fixed --checkpoint weights/ft100-out-cr4.pt
```

脚本对照 [results.csv](results.csv) 检查测试集 NMSE 和 ρ，容差分别为 0.01 dB 和 0.0001。表中还列出入选轮次、选取该模型时的验证分数和源检查点 SHA-256。公开权重已去除优化器状态和运行路径，校验请使用 [SHA256SUMS](weights/SHA256SUMS)。

### 指标计算

`scenario` 为 `in` 或 `out`。将 `DATA_Htest{scenario}.mat` 的 `HT` 重排为 `N × 2 × 32 × 32`，实部、虚部分别减去 0.5。先逐样本计算重建误差能量与信道能量之比，再按文件顺序每 200 条取一次线性均值并转成 dB，最后平均 100 组测试分数。验证集有 150 组。这沿用了 [DCRNetV2](https://github.com/tangshunpu/DCRNetV2) 的评估方式。原文式 (14) 给出线性期望，脚本另输出先在全测试集取均值再转为 dB 的 `global` 分数。

用 `DATA_HtestF{scenario}_all.mat` 中的 `HF_all` 计算前 125 个子载波的频域相关系数 ρ。显存不足时可将评估参数 `--batch-size` 从默认的 200 调小至 1–199，指标仍按每 200 条分组。

## 训练与微调

```bash
python train.py --data COST2100 --scenario in --cr 4 --output runs/in-cr4
python train.py --data COST2100 --scenario out --cr 16 --output runs/out-cr16

# 使用验证集选中的学习率微调 Outdoor
python train.py --data COST2100-Fixed --scenario out --cr 4 \
  --finetune-from weights/original-out-cr4.pt --output runs/ft100-cr4
python evaluate.py --data COST2100-Fixed --checkpoint runs/ft100-cr4/best.pt
```

`train.py` 只读取 `DATA_Htrain{scenario}.mat` 和 `DATA_Hval{scenario}.mat`。`--scenario` 可选 `in` 或 `out`，`--cr` 可选 4、8、16、32、64。每次实验指定独立的 `--output` 目录，在原命令后加 `--resume` 可从 `last.pt` 恢复训练。`best.pt` 保存验证 NMSE 最低的权重。可用 `--epochs`、`--batch-size`、`--lr` 和 `--seed` 覆盖默认设置。

| 训练方式 | 轮次 | 批大小 | 峰值学习率 | 预热轮次 | 余弦衰减下限 | 验证频率 |
|---|---:|---:|---:|---:|---:|---|
| Indoor | 1,000 | 400 | 2e-4 | 30 | 5e-6 | 首轮、每 5 轮和末轮 |
| Outdoor | 1,000 | 200 | 1e-4 | 30 | 5e-6 | 首轮、每 5 轮和末轮 |
| Outdoor `--finetune-from` | 100 | 200 | 1e-3 | 3 | 2e-6 | 每轮 |

所有设置使用 Adam、MSE 和随机种子 42，每步更新学习率。FT100 在 1/4 下尝试了 1e-3 和 4e-3，在 1/16 下尝试了 2e-4 和 1e-3，两组都选中 1e-3。微调采用 BF16 前向、FP32 权重与损失以及融合版 Adam。CUDA 允许 TF32，不支持 CUDA BF16 时使用 FP32。设备和软件版本可能影响重新训练的结果。

[模型实现](models/stripeformer.py)参考原文图 5–7 和第 V-A 节。嵌入维度为 128，Indoor 使用 4 × 4 图块，Outdoor 使用 2 × 2 图块。实现细节包括 4 倍扩展的 GELU MLP、条带内部的逐通道位置卷积、双向交叉注意力共享的查询和键投影，以及输出端 BatchNorm 缩放系数初值 0.025。Indoor 对每条样本随机水平翻转、垂直翻转和相位旋转，对每批样本随机应用 Mixup 和高斯噪声。每项操作概率均为 0.5。

## 引用与许可

模型架构请引用 [Hu 等人的原论文](https://doi.org/10.1109/INFOCOM53939.2023.10229094)，[英文说明](README.md#citation-and-license)提供 BibTeX。本仓库的独立实现及自有材料采用 [MIT + NO CLAUDE（MITNC-1.0）许可](LICENSE)。第三方材料（包括外链数据集）仍适用其原条款；此前按 MIT 发布的版本不受本次变更影响。
