使用 深度学习框架目标检测算法**YOLOv8模型对 **海底生物小目标数据集进行训练 所识别检测水下生物中的海参 海胆 扇贝 海星
@[toc]

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8b7bd5a63ef840148428bc2adafc501c.png)


1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7f7f71a3a3214a3b971113f89a6ecc75.png)


### 海底生物小目标数据集DUO信息表

#### 数据集概述

| 项目 | 内容 |
|------|------|
| **数据集名称** | 海底生物小目标数据集DUO |
| **总图像数量** | 7,782 张 |
| **应用场景** | 水下生物监测、海洋环境研究、水产养殖管理 |
| **目标类别** | `sholothurian`（海参）、`echinus`（海胆）、`scallop`（扇贝）、`tarfish`（鳐鱼） |
| **数据特点** | 色偏、低对比度、光照不均匀、模糊和高噪声等典型水下图像特征 |
| **训练集数量** | 6,671 张 |
| **测试集数量** | 1,111 张 |
| **适用模型** | YOLO 系列（直接可用于训练） |

---

#### 类别标签信息表

| 序号 | 英文名称 | 中文名称 | 备注 |
|------|----------|----------|------|
| 0    | sholothurian | 海参     |      |
| 1    | echinus       | 海胆     |      |
| 2    | scallop       | 扇贝     |      |
| 3    | tarfish       | 鳐鱼     |      |

---

#### 数据集划分及标注统计

| 数据集类型 | 图像数量 | 备注 |
|------------|-----------|------|
| 训练集     | 6,671 张  | 直接用于YOLO训练 |
| 测试集     | 1,111 张  | 用于评估模型性能 |

---

### RUOD数据集补充说明

#### 数据集概述

| 项目 | 内容 |
|------|------|
| **数据集名称** | RUOD数据集 |
| **应用场景** | 水下目标检测，全面评估检测器在不同环境下的性能 |
| **特殊测试集** | 针对雾效应、色偏、光干扰的测试集 |
| **设计目的** | 从不同角度全面评估检测器性能 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8569ea70efde425c91b5e6637fc089c5.png)
海底生物小目标数据集DUO
数据集为yolo格式，可直接用yolo训练

图像总计：7,782张图像。
训练集：6,671张图像。
验证集：1,111张图像

类别：含四种典型的水产养殖生物，即海参（Sea Cucumber）、海胆（Sea Urchin）、扇贝（Scallop）和海星（Starfish）

为了使用 **YOLOv8** 对 **海底生物小目标数据集DUO** 进行目标检测任务，我们将详细介绍如何设置环境、准备数据、训练模型以及进行推理和评估。以下是详细的步骤：

### 一、环境搭建

#### 1. 安装 CUDA 驱动和 Anaconda

确保系统已经安装了 CUDA 驱动，并且可以通过命令 `nvidia-smi` 查看 GPU 信息。

下载并安装 [Anaconda](https://www.anaconda.com/products/distribution) 来管理 Python 环境。

#### 2. 创建 Python 虚拟环境

打开终端或 Anaconda Prompt：

```bash
# 创建名为 underwater_yolo 的环境
conda create -n underwater_yolo python=3.8

# 激活环境
conda activate underwater_yolo
```

#### 3. 安装 PyTorch 和其他依赖

根据 CUDA 版本选择合适的 PyTorch 安装命令：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install ultralytics opencv-python matplotlib numpy tqdm tensorboard scikit-learn
```

验证是否成功：

```python
python -c "import torch; print(torch.cuda.is_available())"
```

应输出 `True`。

### 二、数据准备

假设数据集结构如下（以 YOLO 格式为例）：

```
underwater_dataset/
├── images/
│   ├── train/
│   └── test/
└── labels/
    ├── train/
    └── test/
└── data.yaml
```

创建 `data.yaml` 文件来描述数据集的路径和类别信息：

```yaml
# data.yaml
train: ./underwater_dataset/images/train
val: ./underwater_dataset/images/test

nc: 4  # 类别数量
names: ['sholothurian', 'echinus', 'scallop', 'tarfish']  # 类别名称
```

请确保每个子文件夹内的图像和标签文件名一一对应，且已经按照 `train`, `test` 分割好。

### 三、模型训练

#### 1. 加载预训练模型

从 Ultralytics 加载 YOLOv8 的一个预训练模型作为起点：

```python
from ultralytics import YOLO

model = YOLO('yolov8x.pt')  # 使用较大的模型，因为水下目标检测可能需要更高的精度
```

#### 2. 开始训练

使用您的数据集对模型进行微调：

```python
results = model.train(
    data='path/to/data.yaml',  # 替换为您的 data.yaml 文件路径
    epochs=200,                # 根据需要调整，建议增加epoch数以提高性能
    batch=16,                  # 调整以适应 GPU 内存
    imgsz=1280,                # 增加输入尺寸有助于小目标检测
    project='runs/detect/underwater',
    name='yolov8x_underwater'
)
```

### 四、模型推理

#### 1. 推理单张图片

加载训练好的模型并对新图像进行预测：

```python
from ultralytics import YOLO
import cv2
from PIL import Image

model = YOLO('runs/detect/underwater/yolov8x_underwater/weights/best.pt')
results = model('path/to/new_image.jpg')

# 显示结果
for r in results:
    im_array = r.plot()  # 绘制边界框和标签
    im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
    im.show()
```

#### 2. 批量推理

可以编写脚本来遍历整个文件夹中的所有图像，并应用上述推理步骤。以下是一个简单的批量推理示例：

```python
import os

source_dir = 'path/to/test_images'  # 测试图像所在目录
output_dir = 'runs/detect/output'

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(source_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        img_path = os.path.join(source_dir, filename)
        results = model(img_path)
        
        for r in results:
            im_array = r.plot()
            im = Image.fromarray(im_array[..., ::-1])
            output_path = os.path.join(output_dir, filename)
            im.save(output_path)
            print(f"Saved {output_path}")
```

### 五、模型评估

在测试集上评估模型性能：

```python
metrics = model.val(data='path/to/data.yaml', split='test')
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
```

### 六、处理水下图像挑战

考虑到数据集的特点（如色偏、低对比度等），可以在训练过程中加入一些额外的数据增强策略，例如颜色抖动、对比度调整等：

```python
results = model.train(
    ...
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    mosaic=1.0,
    mixup=0.0,
    ...
)
```

