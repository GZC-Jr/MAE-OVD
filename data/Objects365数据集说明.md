# Objects365 数据集说明（DuskDataSet）

本文档说明 Objects365 数据集的目录结构、标注格式及关键路径配置。

> 重点结论：
>
> - **标注格式**：单行大 JSON（COCO-style），`bbox` 为 `[x, y, w, h]`（左上角 + 宽高）
> - **图像路径**：`{data_root}/images/{patch_dir}/{filename}`
> - **标注路径**：`{data_root}/butian_obj_train.json`
> - **类别文本**：`{data_root}/obj365v1_class_texts.json`

---

## 1. 数据集根目录

```
/mnt/sdd/DuskDataSet/Train_dataset/Objects365/
```

```
Objects365/
├── train/
│   ├── butian_obj_train.json      # 训练标注（5.13 GB，单行大JSON）
│   └── images/                    # 训练图像
│       ├── patch0/
│       ├── patch1/
│       ├── ...
│       └── patch50/
├── obj365v1_class_texts.json     # 类别文本（id -> 名称）
└── obj.names                      # 类别名称列表
```

---

## 2. 标注文件格式

### 2.1 标注文件路径

```
/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/butian_obj_train.json
```

- **格式**：单行大 JSON（COCO-style）
- **大小**：5.13 GB
- **读取方式**：`json.loads(f.readline())`

### 2.2 JSON 结构

```json
{
  "images": [...],      // 图像元数据列表
  "annotations": [...], // 目标框标注列表
  "categories": [...],  // 类别定义列表
  "licenses": [...]     // 许可证信息
}
```

### 2.3 图像元数据（images）

```json
{
  "height": 512,
  "id": 420917,
  "license": 5,
  "width": 769,
  "file_name": "images/patch8/objects365_v1_00420917.jpg",
  "url": ""
}
```

- **`id`**：图像唯一标识
- **`file_name`**：相对于训练集根目录的路径

### 2.4 目标框标注（annotations）

```json
{
  "id": 51,
  "iscrowd": 0,
  "isfake": 0,
  "area": 1584.63,
  "isreflected": 0,
  "bbox": [491.40, 88.19, 35.66, 44.44],
  "image_id": 420917,
  "category_id": 84
}
```

- **`bbox` 格式**：`[x, y, w, h]`
  - `x, y`：目标框**左上角**坐标（像素）
  - `w, h`：目标框**宽高**（像素）
- **`image_id`**：关联的图像 ID
- **`category_id`**：类别 ID（1~365）

### 2.5 类别定义（categories）

```json
[
  {"name": "Person", "id": 1},
  {"name": "Sneakers", "id": 2},
  {"name": "Chair", "id": 3},
  ...
]
```

---

## 3. 类别文本文件

### 3.1 文件路径

```
/mnt/sdd/DuskDataSet/Train_dataset/Objects365/obj365v1_class_texts.json
```

### 3.2 格式

```json
{
  "1": "Person",
  "2": "Sneakers",
  "3": "Chair",
  ...
  "365": "..."
}
```

---

## 4. 数据统计

| 项目 | 数量 |
|------|------|
| 图像总数 | 1,742,292 |
| 标注总数 | 25,407,633 |
| 类别数 | 365 |
| patch 目录数 | 51 (patch0 ~ patch50) |

---

## 5. 图像路径拼接

```python
import json

data_root = "/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train"

with open(f"{data_root}/butian_obj_train.json", 'r') as f:
    data = json.loads(f.readline())

# 获取图像完整路径
image_entry = data['images'][0]
# file_name: "images/patch8/objects365_v1_00420917.jpg"
image_path = f"{data_root}/{image_entry['file_name']}"
# -> /mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/images/patch8/objects365_v1_00420917.jpg
```

---

## 6. 常见操作

### 6.1 读取标注

```python
import json

data_root = "/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train"
ann_file = f"{data_root}/butian_obj_train.json"

with open(ann_file, 'r') as f:
    data = json.loads(f.readline())

images = data['images']       # 1742292 个图像
annotations = data['annotations']  # 25407633 个标注
categories = data['categories']   # 365 个类别
```

### 6.2 根据 image_id 查找图像信息

```python
image_id_to_info = {img['id']: img for img in data['images']}
image_info = image_id_to_info[420917]
# {'height': 512, 'id': 420917, 'width': 769, 'file_name': '...'}
```

### 6.3 根据 image_id 过滤标注

```python
image_id = 420917
boxes = [ann for ann in data['annotations'] if ann['image_id'] == image_id]
```

### 6.4 类别 ID 到名称

```python
with open("/mnt/sdd/DuskDataSet/Train_dataset/Objects365/obj365v1_class_texts.json", 'r') as f:
    class_texts = json.load(f)

category_name = class_texts[str(84)]  # "Traffic light"
```

---

## 7. bbox 格式注意事项

| 格式 | 说明 |
|------|------|
| Objects365 | `[x, y, w, h]` 左上角 + 宽高 |
| COCO | `[x, y, w, h]` 左上角 + 宽高 |
| YOLO | `[cx, cy, w, h]` 中心点 + 宽高（归一化） |
| VOC | `[x1, y1, x2, y2]` 左上 + 右下 |

---

## 8. GT 可视化：坐标转换与映射

### 8.1 可视化脚本

可视化脚本位于：`scripts/vis_obj365_gt.py`

### 8.2 坐标转换流程

```
原始 bbox [x, y, w, h]  (像素坐标)
    ↓ 直接绘制
图像坐标空间  (0 ~ img_width/img_height)
```

### 8.3 完整可视化代码

```python
from PIL import Image, ImageDraw
import json
import random

# 1. 加载标注
DATA_ROOT = "/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train"
ANN_FILE = f"{DATA_ROOT}/butian_obj_train.json"

with open(ANN_FILE, 'r') as f:
    data = json.loads(f.readline())

# 2. 构建 image_id -> annotations 映射
img_to_anns = {}
for ann in data['annotations']:
    img_id = ann['image_id']
    if img_id not in img_to_anns:
        img_to_anns[img_id] = []
    img_to_anns[img_id].append(ann)

# 3. 读取图像并绘制 GT 框
img_info = data['images'][0]
img_id = img_info['id']
img_width = img_info['width']
img_height = img_info['height']
file_name = img_info['file_name']

img_path = f"{DATA_ROOT}/{file_name}"
image = Image.open(img_path).convert('RGB')
draw = ImageDraw.Draw(image)

# 4. 遍历该图像的所有 GT 框
for ann in img_to_anns.get(img_id, []):
    bbox = ann['bbox']  # [x, y, w, h] 像素坐标
    category_id = ann['category_id']

    x, y, w, h = bbox
    x1, y1 = int(x), int(y)          # 左上角
    x2, y2 = int(x + w), int(y + h) # 右下角

    # 生成颜色
    random.seed(category_id)
    color = tuple(random.randint(50, 255) for _ in range(3))

    # 绘制边界框
    for i in range(3):
        draw.rectangle([x1-i, y1-i, x2+i, y2+i], outline=color)

    # 绘制类别标签
    label = str(category_id)
    text_w = len(label) * 8 + 4
    text_h = 16
    draw.rectangle([x1, y1-text_h, x1+text_w, y1], fill=color)
    draw.text((x1+2, y1-text_h+1), label, fill=(255, 255, 255))

# 5. 保存可视化结果
output_path = "/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/VisGT/Objects365/gt_xxxxxx.jpg"
image.save(output_path, quality=95)
```

### 8.4 坐标转换总结

| 步骤 | 操作 | 坐标系 |
|------|------|--------|
| 1 | 读取 `ann['bbox']` | 原始像素坐标 `[x, y, w, h]` |
| 2 | 计算右下角 `[x+w, y+h]` | 原始像素坐标 |
| 3 | `int()` 取整 | 像素坐标（整数） |
| 4 | `draw.rectangle()` | 相对于图像的像素坐标 |

**关键点**：Objects365 的 GT 标注直接以图像像素为参考系，绘制时无需任何缩放或归一化。

---

## 9. 与训练代码的接口

训练配置文件：`configs/pretrain/bitl_ifsd_obj365.py`

```python
data_root = "/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train"
ann_file = "butian_obj_train.json"
class_texts = "/mnt/sdd/DuskDataSet/Train_dataset/Objects365/obj365v1_class_texts.json"
```

---

## 10. mmengine 路径解析规则（**必读**）

> 这一节是写训练配置时最常踩的坑。先把这个规则记住，再去看第 11 节的 cheat sheet。

### 10.1 拼接规则

`mmengine/dataset/base_dataset.py` 的 `full_init()` 会执行：

```python
for data_key, prefix in self.data_prefix.items():
    if not is_abs(prefix) and self.data_root:
        self.data_prefix[data_key] = join_path(self.data_root, prefix)
```

之后 `mmdet/datasets/coco.py` 的 `__getitem__` 用：

```python
img_path = osp.join(self.data_prefix['img'], img_info['file_name'])
```

**最终路径 = `data_root` ⊕ `data_prefix['img']` ⊕ `file_name`**（`⊕` 表示 `os.path.join`）

### 10.2 致命细节：annotation 的 `file_name` 里有没有 `images/` 这一段

| 数据来源 | `file_name` 示例 | 是否含 `images/` |
|---------|------------------|-----------------|
| YOLO-World 官方下载 | `train/patch8/objects365_v1_00420917.jpg` | **否**（用 `train/`） |
| 本仓库 DuskDataSet 原始数据 | `images/patch8/objects365_v1_00420917.jpg` | **是** |
| `obj365_50k_subset/annotations/annotations.json` | `images/patch10/objects365_v1_00495749.jpg` | **是** |
| `obj365_2k_subset/annotations.json` | `images/patch0/objects365_v1_00000847.jpg` | **是** |
| `smoke_subset/annotations.json` | `images/patch8/objects365_v1_00420917.jpg` | **是** |

> 关键：**DuskDataSet 这个版本里 `file_name` 已经带 `images/` 前缀**。如果你把 `data_prefix['img']` 写成 `'images/'`，最终路径会变成 `<data_root>/images/images/...` —— 报 `FileNotFoundError`。

### 10.3 错误示范（**不要这样写**）

```python
# 错误: data_prefix 多套了一层 'images/'
dataset = dict(
    type='YOLOv5Objects365V1Dataset',
    data_root='/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/data/obj365_50k_subset',
    ann_file='annotations/annotations.json',
    data_prefix=dict(img='images/'),  # ❌ file_name 里已经有 images/ 了
)
# 实际解析: <root>/images/ + images/patch7/xxx.jpg = <root>/images/images/patch7/xxx.jpg
# 报错: FileNotFoundError: .../obj365_50k_subset/images/images/patch7/objects365_v1_00358753.jpg
```

### 10.4 正确写法（**两种都 OK，按你选的 layout 二选一**）

```python
# 方案 A: data_root 指向 subset 目录(里面带 images/ 软链),data_prefix=''
dataset = dict(
    type='YOLOv5Objects365V1Dataset',
    data_root='/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/data/obj365_50k_subset',
    ann_file='annotations/annotations.json',
    data_prefix=dict(img=''),  # ✅
)
# 解析: <root>/ + images/patch7/xxx.jpg = <root>/images/patch7/xxx.jpg  ✅

# 方案 B: data_root 直接指到包含 patchN/ 的目录,data_prefix=''
dataset = dict(
    type='YOLOv5Objects365V1Dataset',
    data_root='/mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/',
    ann_file='butian_obj_train.json',
    data_prefix=dict(img=''),  # ✅
)
# 解析: <root>/ + images/patch7/xxx.jpg = <root>/images/patch7/xxx.jpg  ✅
```

### 10.5 `data_prefix` 是否能写绝对路径？

**能**。如果 `is_abs(prefix) == True`，`full_init()` 不会拼 `data_root`，直接用 prefix 本身（详见上面 10.1 的 if 分支）。但这会跳过 `data_root` 的语义检查，**不推荐**——会让人误以为 `data_root` 起作用了。

### 10.6 验证路径解析是否正确（**写完 config 后必跑**）

任何新 config 写完后，先在 Python 里 dry-run 一下，别等 `torchrun` 拉起来再炸：

```python
from mmengine.config import Config
from mmyolo.registry import DATASETS
import os.path as osp

cfg = Config.fromfile('configs/pretrain/<your_config>.py')
ds_cfg = cfg.<your_subset_var>['dataset']

ds = DATASETS.build(dict(**ds_cfg, lazy_init=True))
ds.full_init()  # 这步会读 annotations.json 并 resolve data_prefix

print('resolved data_prefix[img]:', repr(ds.data_prefix['img']))

# 抽 5 个 sample 验真实文件存在
import random
random.seed(0)
for i in random.sample(range(len(ds)), 5):
    info = ds.get_data_info(i)
    full = osp.join(ds.data_prefix['img'], info['img_path'])
    assert osp.exists(full), f'MISSING: {full}'
    print('  OK:', info['img_path'])
```

---

## 11. 本仓库 subsets 一览

### 11.1 三个 subset 的物理布局

| 目录 | 标注文件 | 图像来源 | 总图片数 |
|------|---------|---------|---------|
| `data/smoke_subset/` | `annotations.json` | `images` symlink → `.../Objects365/train/images` | 100 |
| `data/obj365_2k_subset/` | `annotations.json`（**没有** `annotations/` 子目录） | 无 symlink，**需 `data_root` 指向完整数据** | 2,000 |
| `data/obj365_50k_subset/` | `annotations/annotations.json` | `images` symlink → `.../Objects365/train/images` | 50,000 |

```bash
data/
├── smoke_subset/
│   ├── annotations.json
│   └── images -> /mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/images
├── obj365_2k_subset/
│   └── annotations.json                      # 只有标注，没有 symlink
└── obj365_50k_subset/
    ├── annotations/annotations.json
    └── images -> /mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/images
```

### 11.2 配套 config 与（data_root, ann_file, data_prefix）三元组

| Config | data_root | ann_file | data_prefix | 备注 |
|--------|-----------|----------|-------------|------|
| `configs/pretrain/v2_l_bitl_pan_smoke_subset.py` | `data/smoke_subset` | `annotations.json` | `''` | 100 张，1 卡 1 epoch 烟测 |
| `configs/pretrain/v2_l_bitl_pan_obj365_2k_5ep.py` | `/mnt/sdd/.../Objects365/train/` | 绝对路径 `data/obj365_2k_subset/annotations.json` | `''` | 2k 张；无 symlink 所以 `data_root` 指原始数据 |
| `configs/pretrain/v2_l_bitl_pan_obj365_5ep_smoke.py` | `/mnt/sdd/.../Objects365/train` | `butian_obj_train_v1only_clean.json` | `''` | 完整 Objects365 管线烟测 |
| `configs/pretrain/v2_l_bitl_pan_50k_50ep_2gpu.py` | `data/obj365_50k_subset` | `annotations/annotations.json` | `''` | 50k 张，2 卡 50 epoch 生产训练 |

### 11.3 `class_text_path` 的两种选择

| 来源 | 路径 | 适用 config |
|------|------|------------|
| 共享（YOLO-World） | `/mnt/sdc/V4R/GZC/workspace/code/YOLO-World/data/texts/obj365v1_class_texts.json` | smoke / 2k / 50k 三个 config 都用这个 |
| 本地（DuskDataSet） | `/mnt/sdd/DuskDataSet/Train_dataset/Objects365/obj365v1_class_texts.json` | `v2_l_bitl_pan_obj365_5ep_smoke.py` 用这个 |

两个文件内容相同（365 个类别），选哪个都行。**别两个混着改**——以后 class 列表变化时改一个就行。

### 11.4 新增 subset 时的 checklist

如果以后又采了别的子集（10k、100k、full …），按这个清单：

1. **生成 annotations**：用 `select_subset.py`（在 `tools/` 里）或 `coco_subset.py` 脚本；保证 `file_name` 与原始标注一致（带 `images/` 前缀）。
2. **建立 `images` symlink**（如果 subset 目录想独立指 `data_root`）：

   ```bash
   ln -s /mnt/sdd/DuskDataSet/Train_dataset/Objects365/train/images \
         /mnt/sdc/V4R/GZC/workspace/code/MAE-OVD/data/<your_subset>/images
   ```
3. **写新 config**，三件套 = (`data_root`, `ann_file`, `data_prefix=''`)，**不写 `'images/'`**。
4. **跑 10.6 的 dry-run 验证**，5 个随机样本 `osp.exists` 全部 True 才能 `torchrun`。
5. **先小 batch / 1 epoch 烟测**再上全量。

---

## 12. 常见错误速查表

| 报错 / 现象 | 真正原因 | 修复方法 |
|------------|---------|---------|
| `FileNotFoundError: .../<root>/images/images/patch7/xxx.jpg` | `data_prefix['img']` 写了 `'images/'`，与 `file_name` 里的 `images/` 重复 | 改成 `data_prefix=dict(img='')` |
| `FileNotFoundError: .../<root>/patch7/xxx.jpg` | `data_prefix['img']` 写成了 `''` 但 `data_root` 已经带 `images/`，少一层 | 把 `data_root` 改成不包含 `images/` 的目录 |
| 数据加载极慢（`data_time` 远大于 `time`） | 图像是网络盘/NFS，I/O 瓶颈 | `num_workers` 调到 `8` 或更多；`persistent_workers=True` |
| `RuntimeError: DataLoader worker (pid X) is killed by signal: Bus error` | symlink 断了 / NFS 断了 | `ls -la <subset>/images` 验 symlink；`ls <symlink_target>` 验目标 |
| `KeyError: 'images'` | 标注文件不是单 JSON 而是 JSONL；或文件被截断 | `head -c 1 <ann.json> | od -c` 看头几个字节；重新跑 subset 提取 |
| `AssertionError: ...patchX/xxx.jpg ... min_size=32` | 训练时启用了 `filter_cfg.min_size=32`，但 subset 里有小于 32 px 边的图 | 把 `filter_cfg.min_size` 调到 16（参考 50k_50ep_2gpu config） |

---

## 13. 与 mmengine / mmcv 版本的兼容

本仓库的 `ptt` 依赖：

| 包 | 版本 | 备注 |
|----|------|------|
| `mmengine` | 0.10.4 | `BaseDataset.full_init()` 的路径拼接逻辑在该版本生效 |
| `mmdet` | 3.3.0 | `Objects365V1Dataset` → `CocoDataset` |
| `mmyolo` | 自定义 | `YOLOv5Objects365V1Dataset` 加 `BatchShapePolicy` 但**不重写**路径 |
| `torch` | 2.1.2+cu121 | 路径相关 API 稳定 |

> 如果升级 `mmengine` ≥ 0.11 或 `mmdet` ≥ 4.0，路径解析行为可能变。先跑 10.6 的 dry-run 验证再迁移。
