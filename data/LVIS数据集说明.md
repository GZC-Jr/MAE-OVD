# LVIS 数据集说明（DuskDataSet）

本文档说明 LVIS（Larse Vocabulary Instance Segmentation）数据集的目录结构、标注格式及关键路径配置。

> 重点结论：
>
> - **标注格式**：JSON，bbox 为 `[x, y, w, h]`（左上角 + 宽高）
> - **图像路径**：与 COCO 共享图像（`images/train2017/` 等）
> - **Minival**：与 COCO val2017 相同（5000 张图像）
> - **类别数**：1203 个类别（长尾分布）

---

## 1. 数据集根目录

```
/mnt/sdd/DuskDataSet/Train_dataset/LVIS/
```

```
LVIS/
├── annotations/                           # 标注文件
│   ├── lvis_v1_train.json                 # 训练集标注（完整）
│   ├── lvis_v1_val.json                   # 验证集标注
│   ├── lvis_v1_trainval.json              # 训练+验证集合并
│   └── lvis_val_5000.pkl                 # Minival 标注（pickle）
├── train2017/                             # 训练图像（与 COCO 共享）
├── val2017/                               # 验证图像（与 COCO 共享）
├── test2017/                              # 测试图像
├── lvis_v1_train.json                     # 软链接到 annotations/
├── lvis_v1_minival_inserted_image_name.json  # Minival 标注（含图像名）
├── LVIS_v1.0.tar.gz                       # 完整数据包（约 28 GB）
├── dsdl_Det_full.zip                       # DSDL 检测完整包
└── dsdl_InsSeg_lite.zip                   # DSDL 实例分割轻量包
```

---

## 2. 数据划分

| Split | 图像数量 | 标注文件 | 说明 |
|-------|---------|---------|------|
| **Train** | ~100k | `lvis_v1_train.json` | 完整训练集 |
| **Val** | ~20k | `lvis_v1_val.json` | 标准验证集 |
| **Minival** | 5,000 | `lvis_v1_minival_inserted_image_name.json` | 与 COCO val2017 相同 |
| **Test** | ~20k | `lvis_v1_image_info_test_challenge.json` | 测试集（需提交到 LVIS 服务器） |

> **关键**：Minival 与 COCO val2017 图像完全相同，但标注不同。

---

## 3. 标注文件格式

### 3.1 JSON 结构

```json
{
  "info": {...},
  "images": [...],        // 图像元数据
  "annotations": [...],   // 目标框/分割标注
  "categories": [...]     // 1203 个类别定义
}
```

### 3.2 图像元数据（images）

```json
{
  "id": 364,
  "width": 640,
  "height": 480,
  "file_name": "000000364.jpg",
  "license": 1,
  "coco_url": "",
  "flickr_url": "",
  "date_captured": "2013-11-14 16:32:52"
}
```

### 3.3 目标框标注（annotations）

```json
{
  "id": 10234,
  "image_id": 364,
  "category_id": 1,
  "bbox": [98.5, 123.0, 45.2, 67.8],
  "area": 3052.56,
  "segmentation": [[...]],  // RLE 或 polygon
  "iscrowd": 0
}
```

- **`bbox` 格式**：`[x, y, w, h]`
  - `x, y`：目标框**左上角**坐标
  - `w, h`：目标框**宽高**
- **`category_id`**：类别 ID（1~1203）
- **`iscrowd`**：0=单个实例，1=密集堆叠

### 3.4 类别定义（categories）

```json
{
  "id": 1,
  "name": "aerosol_can",
  "synonym": "spray can",
  "def": "a metal container that holds a product under pressure",
  "frequency": "f"
}
```

- **`frequency`**：频率标签
  - `c` = common（常见）
  - `f` = frequent（频繁）
  - `r` = rare（稀有）

---

## 4. 类别统计

| 频率 | 数量 |
|------|------|
| Common (c) | ~约 400 |
| Frequent (f) | ~约 400 |
| Rare (r) | ~约 400 |
| **总计** | **1203** |

> LVIS 的核心特点是**长尾分布**，稀有类别（r）样本少但类别多。

---

## 5. bbox 格式对比

| 数据集 | bbox 格式 | 说明 |
|--------|---------|------|
| LVIS | `[x, y, w, h]` | 左上角 + 宽高 |
| COCO | `[x, y, w, h]` | 左上角 + 宽高 |
| Objects365 | `[x, y, w, h]` | 左上角 + 宽高 |
| YOLO | `[cx, cy, w, h]` | 中心点 + 宽高（归一化） |
| VOC | `[x1, y1, x2, y2]` | 左上 + 右下 |

---

## 6. 常见操作

### 6.1 读取标注

```python
import json

lvis_root = "/mnt/sdd/DuskDataSet/Train_dataset/LVIS"

with open(f"{lvis_root}/annotations/lvis_v1_val.json", 'r') as f:
    data = json.load(f)

images = data['images']       # ~20k 图像
annotations = data['annotations']  # ~... 个标注
categories = data['categories']   # 1203 个类别
```

### 6.2 加载 Minival

```python
import json

lvis_root = "/mnt/sdd/DuskDataSet/Train_dataset/LVIS"

with open(f"{lvis_root}/lvis_v1_minival_inserted_image_name.json", 'r') as f:
    minival = json.load(f)

images = minival['images']       # 5000 张
annotations = minival['annotations']  # 对应标注
```

### 6.3 根据 image_id 查找标注

```python
image_id = 364
boxes = [ann for ann in data['annotations'] if ann['image_id'] == image_id]
```

### 6.4 类别 ID 到名称

```python
cat_id_to_name = {cat['id']: cat['name'] for cat in data['categories']}
category_name = cat_id_to_name[1]  # "aerosol_can"
```

---

## 7. 图像路径拼接

### 7.1 与 COCO 共享图像

LVIS 使用与 COCO 相同的图像文件：

```python
import os.path as osp

lvis_root = "/mnt/sdd/DuskDataSet/Train_dataset/LVIS"
coco_root = "/mnt/sdd/DuskDataSet/Train_dataset/COCO"

image_entry = data['images'][0]
file_name = image_entry['file_name']  # "000000364.jpg"

# 训练图像路径
train_img_path = osp.join(lvis_root, "train2017", file_name)
# 或从 COCO 软链接
train_img_path = osp.join(coco_root, "train2017", file_name)
```

### 7.2 完整路径参考

| Split | 路径 |
|-------|------|
| Train images | `/mnt/sdd/DuskDataSet/Train_dataset/LVIS/train2017/` |
| Val images | `/mnt/sdd/DuskDataSet/Train_dataset/LVIS/val2017/` |
| Test images | `/mnt/sdd/DuskDataSet/Train_dataset/LVIS/test2017/` |

---

## 8. 与 COCO 数据集的关系

| 方面 | COCO | LVIS |
|------|------|------|
| 图像 | 相同 | 相同（共享） |
| 类别数 | 80 | 1203 |
| 标注风格 | bbox + segmentation | bbox + segmentation |
| Minival | - | 与 COCO val2017 相同 |
| 分布 | 相对均衡 | 长尾分布 |

---

## 9. 在本项目中的使用

### 9.1 YOLO-World 配置

```python
# YOLO-World/configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py
lvis_root = "/mnt/sdd/DuskDataSet/Train_dataset/LVIS"
ann_file = "lvis_v1_minival_inserted_image_name.json"
```

### 9.2 PTT 验证脚本

```python
# PTT/tests/validate/validate_mraw_weighted_lvis_50ep.py
lvis_root = "/mnt/sdd/DuskDataSet/Train_dataset/LVIS"
ann_file = "lvis_v1_minival_inserted_image_name.json"
```

### 9.3 数据加载示例

```python
import json
import os.path as osp

LVIS_ROOT = "/mnt/sdd/DuskDataSet/Train_dataset/LVIS"
ANN_FILE = f"{LVIS_ROOT}/lvis_v1_minival_inserted_image_name.json"
VAL_IMAGES = f"{LVIS_ROOT}/val2017"

with open(ANN_FILE, 'r') as f:
    lvis_data = json.load(f)

# 获取图像元数据
images = {img['id']: img for img in lvis_data['images']}

# 获取图像完整路径
img_info = images[1]
img_path = osp.join(VAL_IMAGES, img_info['file_name'])
```

---

## 10. 常见问题

| 问题 | 解答 |
|------|------|
| Minival 与 val2017 相同吗？ | 是的，Minival 就是 COCO val2017 的 5000 张图像 |
| LVIS 图像在哪？ | 在 `train2017/`, `val2017/`, `test2017/` 目录下 |
| 如何识别稀有类别？ | 查看 `categories` 中的 `frequency` 字段 |
| 1203 个类别可以只用部分吗？ | 可以，通过筛选 `frequency` 或随机采样 |

---

## 11. 参考链接

- [LVIS 官网](https://www.lvisdataset.org/)
- [LVIS 论文](https://arxiv.org/abs/1908.03195)
- [LVIS 评估服务器](https://eval.ai/web/challenges/challenge-page/675/overview)
