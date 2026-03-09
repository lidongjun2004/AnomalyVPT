# AnomalyVPT

基于 CLIP 视觉-语言模型的异常检测方法，通过 Visual Prompt Tuning 实现零样本/少样本工业异常检测与定位。支持 MVTec AD、VisA、MPDD 数据集。

## 环境需求

| 项目 | 要求 |
|------|------|
| 操作系统 | Linux (Ubuntu 20.04/22.04) |
| Python | 3.8+ |
| GPU | NVIDIA GPU，显存 ≥ 16GB（推荐 RTX 4090 / A100） |
| CUDA | 11.8+ |
| cuDNN | 8.x |

## 安装步骤

### 1. 创建 Conda 环境

```bash
conda create -n anomalyvpt python=3.8 -y
conda activate anomalyvpt
```

### 2. 安装 PyTorch（根据 CUDA 版本选择）

CUDA 11.8：

```bash
pip install torch==2.0.0 torchvision==0.15.0 --index-url https://download.pytorch.org/whl/cu118
```

CUDA 12.1：

```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

### 3. 安装其他依赖

```bash
pip install -r requirements.txt
```

### 4. 下载预训练权重

在项目根目录创建 `pretrained/` 文件夹，并下载对应的 CLIP 预训练权重：

```bash
mkdir -p pretrained
```

| 模型 | 权重文件 | 下载地址 |
|------|---------|---------|
| ViT-L-14-336 | `pretrained/ViT-L-14-336px.pt` | [OpenAI CLIP](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt) |
| ViT-B-16 | `pretrained/ViT-B-16px.pt` | [OpenAI CLIP](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb82f328b2f6/ViT-B-16.pt) |
| EVA02-CLIP-L-14-336 | `pretrained/EVA02_CLIP_L_336_psz14_s6B.pt` | [EVA-CLIP](https://huggingface.co/QuanSun/EVA-CLIP/tree/main) |

## 数据集准备

将数据集放到统一的数据根目录下，目录结构如下：

```
<DATASET_ROOT>/
├── mvtec_ad/
│   └── mvtec_anomaly_detection/
│       ├── bottle/
│       ├── cable/
│       └── ...
└── VisA/
    └── visa/1cls/
        ├── candle/
        ├── capsules/
        └── ...
```

然后修改配置文件中的数据集路径。以 `configs/ViT-L-14-336.yaml` 为例，将 `DATASET.ROOT` 改为你的数据根目录：

```yaml
DATASET:
  ROOT: "/your/dataset/root/"
```

## 训练

使用 `train_gpu.sh` 脚本在 MVTec AD 数据集上训练：

```bash
bash train_gpu.sh
```

脚本默认配置：
- 配置文件：`configs/ViT-L-14-336.yaml`
- 数据集：MVTec AD
- 80 个 epoch，batch size 32

也可以直接运行 `main.py` 自定义参数：

```bash
python main.py \
    --config-file ./configs/ViT-L-14-336.yaml \
    --output-dir ./output/train/my_experiment/ \
    --name mvtec \
    --seed 1003 \
    --device 0 \
    --pixel
```

**参数说明：**

| 参数 | 说明 |
|------|------|
| `--config-file` | YAML 配置文件路径 |
| `--output-dir` | 输出目录（日志、模型权重） |
| `--name` | 数据集名称：`mvtec` / `visa` / `mpdd` |
| `--seed` | 随机种子（负数则不固定） |
| `--device` | GPU 编号 |
| `--pixel` | 启用像素级异常分割 |
| `--resume` | 从 checkpoint 恢复训练 |

训练输出保存在 `--output-dir` 下，包括：
- `model-latest.pth.tar`：最新 checkpoint
- `model-ep{N}.pth.tar`：每 3 个 epoch 的 checkpoint
- `file.log`：训练日志

## 测试

### 单个模型测试

```bash
python main.py \
    --config-file ./configs/ViT-L-14-336.yaml \
    --resume ./output/train/<your_experiment>/model-latest.pth.tar \
    --output-dir ./output/test/my_test/ \
    --name visa \
    --eval \
    --device 0 \
    --pixel \
    --vis
```

**额外参数：**

| 参数 | 说明 |
|------|------|
| `--eval` | 切换为测试模式 |
| `--vis` | 保存可视化结果到 `vis_test_img/` |

### 批量测试（遍历所有 checkpoint）

使用 `test_gpu.sh` 脚本，会自动遍历训练过程中保存的所有 checkpoint：

```bash
bash test_gpu.sh
```

运行前请修改脚本中的以下变量：
- `trainset`：训练时使用的数据集
- `testset`：测试时使用的数据集
- 其他超参数需与训练时一致，以正确定位模型路径

### 训练 + 测试一键执行

```bash
bash train+test_gpu.sh
```

## 检测结果

实验设置：在 MVTec AD 上训练，在 VisA 上进行跨数据集测试。

### 训练集评估结果（MVTec AD）

| 类别 | i_auroc | i_aupr | p_auroc |
|------|---------|--------|---------|
| bottle | 89.60 | 96.88 | 88.15 |
| cable | 89.97 | 94.21 | 78.06 |
| capsule | 93.22 | 98.58 | 93.60 |
| carpet | 99.96 | 99.99 | 98.77 |
| grid | 98.41 | 99.41 | 94.53 |
| hazelnut | 90.79 | 94.65 | 94.76 |
| leather | 99.69 | 99.89 | 98.38 |
| metal_nut | 95.99 | 99.09 | 66.47 |
| pill | 82.98 | 96.53 | 84.01 |
| screw | 84.44 | 94.34 | 97.09 |
| tile | 99.17 | 99.69 | 90.92 |
| toothbrush | 87.22 | 95.40 | 90.96 |
| transistor | 83.46 | 82.78 | 63.33 |
| wood | 96.67 | 98.95 | 93.32 |
| zipper | 85.43 | 96.00 | 91.37 |
| **mean** | **91.80** | **96.43** | **88.25** |

### 测试集评估结果（VisA）

| 类别 | i_auroc | i_aupr | p_auroc |
|------|---------|--------|---------|
| candle | 95.55 | 96.27 | 98.83 |
| capsules | 89.28 | 94.26 | 94.39 |
| cashew | 90.12 | 95.49 | 92.08 |
| chewinggum | 98.84 | 99.49 | 99.58 |
| fryum | 94.52 | 97.35 | 93.66 |
| macaroni1 | 80.38 | 82.29 | 96.16 |
| macaroni2 | 59.19 | 58.34 | 96.72 |
| pcb1 | 90.53 | 91.27 | 91.43 |
| pcb2 | 71.94 | 73.47 | 91.36 |
| pcb3 | 65.35 | 68.76 | 89.94 |
| pcb4 | 91.44 | 91.70 | 94.73 |
| pipe_fryum | 99.08 | 99.61 | 94.09 |
| **mean** | **85.52** | **87.36** | **94.42** |

## 项目结构

```
AnomalyVPT/
├── main.py                  # 主入口（训练/测试）
├── requirements.txt         # Python 依赖
├── train_gpu.sh             # 训练脚本
├── test_gpu.sh              # 批量测试脚本
├── train+test_gpu.sh        # 训练+测试一键脚本
├── configs/                 # 配置文件
│   ├── default.py           # 默认配置定义
│   ├── ViT-L-14-336.yaml    # ViT-L-14-336 配置
│   ├── ViT-B-16-224.yaml    # ViT-B-16 配置
│   ├── eva02_l14_336.yaml   # EVA02-CLIP 配置
│   └── ...
├── src/                     # 源代码
│   ├── train.py             # 训练逻辑
│   ├── test.py              # 测试逻辑
│   ├── helper.py            # 模型构建与加载
│   ├── datasets/            # 数据集定义与加载
│   ├── models/              # 模型定义
│   ├── utils/               # 工具函数（指标、可视化、损失等）
│   ├── open_clip/           # OpenAI CLIP 实现
│   ├── new_open_clip/       # 新版 CLIP 实现
│   └── eva_clip/            # EVA-CLIP 实现
├── pretrained/              # 预训练 CLIP 权重（需自行下载）
└── output/                  # 训练/测试输出
```
