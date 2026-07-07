# UniADet 非官方复现说明

本仓库是论文 [One Language-Free Foundation Model Is Enough for Universal Vision Anomaly Detection](https://arxiv.org/abs/2601.05552) 的非官方实现与实验复现，不代表原作者官方代码或官方结果。

论文提出的 UniADet 是一个 language-free 的通用视觉异常检测框架。这里整理的是本实现中 baseline 在 5 个工业数据集上的 epoch 15 评测结果，并与论文中 UniADet† 的 zero-shot 结果对比。UniADet† 对应 CLIP ViT-L/14@336px，与本实现 baseline 的骨干设置最接近。

## 评测设置

- 模型：`UniADet-ZS-LateFusion`
- Backbone：`CLIP ViT-L/14@336px`
- Checkpoint：`epoch_15.pth` / 训练日志中的 epoch 15 online eval
- Anomaly map 融合：多层 anomaly map 直接取 mean
- Image score：`image_score_mode=final_mean`
- Gaussian smoothing：`gaussian_sigma=4.0`
- Mask 评测：日志中标记为 `Resized-mask evaluation (paper-aligned fixed-size masks)`
- 训练/测试协议：评测 MVTec、BTAD、DTD、SDD/KSDD 时使用 VisA 训练得到的 checkpoint；评测 VisA 时按论文协议使用 MVTec 训练得到的 checkpoint。MVTec、BTAD、DTD、SDD/KSDD 使用单独 eval log；VisA 使用训练 log 中 epoch 15 的 online eval。

## 指标对应关系

| 论文指标 | 本实现日志字段 | 含义 |
|:--|:--|:--|
| I-AUROC | `Sample-AUROC` | 图像级 AUROC |
| I-AUPR | `Sample-AP` | 图像级 AP/AUPR |
| P-AUROC | `Pixel-AUROC` | 像素级 AUROC |
| P-AUPR | `Pixel-AP` | 像素级 AP/AUPR |

## 本实现 Baseline 结果

| Dataset | Train source | Pixel-AUROC | Pixel-AP | Image-AUROC | Image-AP |
|:--|:--|--:|--:|--:|--:|
| MVTec | VisA | 91.1 | 44.0 | 93.3 | 96.8 |
| VisA | MVTec | 95.3 | 27.6 | 88.4 | 90.5 |
| BTAD | VisA | 94.3 | 49.3 | 94.2 | 98.6 |
| DTD | VisA | 97.6 | 65.8 | 95.0 | 98.1 |
| SDD/KSDD | VisA | 97.6 | 28.7 | 96.9 | 86.0 |
| Mean | - | 95.2 | 43.1 | 93.6 | 94.0 |

说明：本地日志目录命名为 `SDD`，类别名为 `electrical commutators`，与论文 Table 2/Table 24 中的 KSDD 条目对应。因此对比表中将其记为 `SDD/KSDD`。

## 与论文 UniADet† 结果对比

下面只比较用户关心的 Image/Pixel 的 AUC 和 AP。差值为 `本实现 - 论文`，单位均为百分点。

| Dataset | Paper Image-AUC | Ours Image-AUC | Δ | Paper Image-AP | Ours Image-AP | Δ | Paper Pixel-AUC | Ours Pixel-AUC | Δ | Paper Pixel-AP | Ours Pixel-AP | Δ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| MVTec | 92.4 | 93.3 | +0.9 | 96.1 | 96.8 | +0.7 | 91.8 | 91.1 | -0.7 | 42.8 | 44.0 | +1.2 |
| VisA | 88.0 | 88.4 | +0.4 | 89.1 | 90.5 | +1.4 | 95.8 | 95.3 | -0.5 | 28.0 | 27.6 | -0.4 |
| BTAD | 96.4 | 94.2 | -2.2 | 97.8 | 98.6 | +0.8 | 95.7 | 94.3 | -1.4 | 42.8 | 49.3 | +6.5 |
| DTD | 98.1 | 95.0 | -3.1 | 99.1 | 98.1 | -1.0 | 98.4 | 97.6 | -0.8 | 64.3 | 65.8 | +1.5 |
| SDD/KSDD | 96.3 | 96.9 | +0.6 | 83.4 | 86.0 | +2.6 | 98.1 | 97.6 | -0.5 | 31.8 | 28.7 | -3.1 |
| Mean | 94.2 | 93.6 | -0.6 | 93.1 | 94.0 | +0.9 | 96.0 | 95.2 | -0.8 | 41.9 | 43.1 | +1.2 |

## 简要观察

- 图像级：本实现在 MVTec、VisA 和 SDD/KSDD 上略高于论文 UniADet†，但在 BTAD、DTD 上低于论文；5 个数据集平均 Image-AUC 低约 0.6 个百分点，Image-AP 高约 0.9 个百分点。
- 像素级：本实现 Pixel-AUC 平均低约 0.8 个百分点，但 Pixel-AP 平均高约 1.2 个百分点；其中 BTAD 的 Pixel-AP 高出较多，SDD/KSDD 的 Pixel-AP 低于论文。
- VisA 修正后图像级结果略高于论文，像素级结果小幅低于论文；当前主要负差距来自 BTAD/DTD 的 Image-AUC。

## 论文缺失信息与本实现选择

论文主文和附录给出了核心公式、训练 epoch、feature layer 组合以及 zero-shot/few-shot 协议，但缺少一些会显著影响复现的实现细节。因此，本仓库中的以下设置应理解为我的复现尝试，部分工程框架沿用了 VisualAD 仓库的代码风格和数据/评测组织方式，而不是论文作者明确公布的官方配置。

| 复现关键点 | 论文中缺失的信息 | 本实现中的选择 |
|:--|:--|:--|
| 优化器与训练超参 | optimizer、batch size、weight decay、LR schedule 未完整给出 | `AdamW`，LR `1e-3`，weight decay `0.01`，batch size `8`，训练 `15` epochs，`CosineAnnealingLR(T_max=epoch, eta_min=0.1*lr)` |
| 随机性 | 随机种子未给出 | 训练 seed 默认 `111`；测试 seed 默认 `42`；设置 PyTorch/NumPy/Python random seed，并关闭 cudnn benchmark |
| ViT feature hook | feature hook 的精确位置未说明 | 使用第 `12/15/18/21/24` 层；CLIP 分支在对应 transformer block 输出后取 token，并经过 `ln_post`，再拆分 CLS token 与 patch tokens |
| `W_cls^l` / `W_seg^l` | 初始化方式与 logit scaling 未说明 | 每层独立 `W_cls^l`、`W_seg^l`，shape 为 `2 x dim`，`normal_(std=0.02)` 初始化；feature/weight 先 L2 normalize，再除以 temperature `0.07` 得到 logits |
| 损失函数 | Focal/Dice 完整参数未说明 | 分类使用 per-layer cross entropy；分割使用 per-layer Focal + Dice。Focal: `alpha=0.25`、`gamma=2.0`、`balance_index=1`、`smooth=1e-5`；Dice smooth 为 `1`。实验脚本中 `cls_loss_weight=1.0`、`seg_loss_weight=2.0` |
| CAA | Class-Aware Augmentation 的完整实现未给出 | 我的实现是 class-aware grid mosaic / grid crop：概率 `0.5` 触发，grid size 从 `[2,3]` 采样；mosaic 在同类样本内拼接，normal 样本优先从同类 normal 采样；crop 优先裁含 anomaly 的格子 |
| auxiliary train split | 具体训练文件列表未给出 | 直接读取各数据集本地 `meta.json` 的 `test` split 作为 auxiliary train split，符合论文“用测试数据作为 auxiliary training data”的描述，但具体文件列表依赖本地 JSON |
| few-shot reference | reference 采样 seed 未给出 | 当前 README 汇总的是 zero-shot baseline；few-shot reference 采样没有作为本表结果的一部分固定发布 |
| 指标脚本 | pixel AUPR / AUPRO 的脚本细节未给出 | Pixel/Image AP 使用 `sklearn.metrics.average_precision_score`；AUROC 使用 `roc_auc_score`；当前 `Pixel-AUPRO` 在代码中置为 `0`，本 README 不比较 AUPRO |
| 评测 mask 尺寸 | pixel metric 是否用原图 mask 未完全明确 | 主表采用 resized-mask 评测，日志中为 `paper-aligned fixed-size masks`；代码也支持 original-size 评测，但本表未使用 |


## 致谢

本实现整理过程中参考并沿用了 [VisualAD](https://github.com/7HHHHH/VisualAD) 的部分工程组织、数据读取和评测代码思路。感谢 VisualAD 作者开源相关实现。

## 论文结果来源

论文对照数字来自 arXiv v1 PDF 的工业 zero-shot 主表：Table 2，UniADet† 列。更细的 per-category 数字可见论文附录中的 Table 12（MVTec）、Table 15（VisA）、Table 18（BTAD）、Table 21（DTD）和 Table 24（KSDD）。
