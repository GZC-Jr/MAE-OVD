# TesseraPAN 设计裁决书

> **目的**：把 `maeovd/models/necks/tessera_pan.py` 里所有"声称 vs 实现"不一致的地方摆到桌面上，给出技术判断，并把"代码改不改"和"文档怎么写"分开裁决。
>
> **读者**：GZC、可能还有后续接手 v3 的人。
>
> **性质**：决策文档，**不是代码改动**。每一条都给"默认建议"，但等 GZC 拍板。

> **2026-08-14 当前裁决**：TesseraPAN 已证明 checkpoint 兼容、初始输出
> 等价和四模块可训练。修正后的锁定候选在 606 图开发集六指标与 RepVL
> 持平，但在额外 606 图 image-disjoint audit1 上仅 APs 持平，其余五项各低
> 0.001，成对审计失败。之后预注册的 4k 完整 Objects365 方向性 probe 在
> 未观察的 audit2 上六项均高于 RepVL，达到该短预算 gate；这只允许进入
> 固定预算、多 seed 的后续验证，仍不能宣称替代 RepVL-PAN。第 1--6 节保留为
> 2026-07-11 的历史推理，不再代表当前实现或实验结论；当前权威实现说明
> 和结果分别见 `docs/tessera_pan.md` 与本文第 7--9 节。

> **2026-08-13 勘误**：本文关于 `scale=0` 时 scale 本身无法获得梯度的
> 推导错误。对 `y=x+s f(x)`，`dL/ds=<dL/dy,f(x)>`，并不含 `s`。
> 当前实现因此将 ToA-SAG/CMB 的 scale 置零以获得严格初始等价，同时保留
> 首步激活；TIA 现同样采用 `scale=0`，并以小非零 output projection 保证
> scale 首步、affinity 支路第二步激活。当前权威
> 说明见 `docs/tessera_pan.md`，下文保留为历史决策记录。

---

## 0. 上下文速读（为什么需要这份裁决书）

TesseraPAN 设计了一个 epoch-0 不变量：训练起点 forward 输出应当
bit-identical 于 RepVL-PAN，从而从同一个 YOLO-World v2-l checkpoint
开始。这个不变量只保证起点一致，不保证微调后的 AP 单调上升。

但代码与文档之间**至少存在 5 处不一致**。两份训练日志（2026-07-11 17:20 和 18:51）显示两次都因为训练起点这个不变量没真正成立，导致 epoch 1 出现 `loss_cls` 从 3.36 反弹到 4.99 的漂移，最终两次都没产出 epoch checkpoint 就停了。

下文逐条裁决。

---

## 1. 零初始化的"实际值"和"声称值"不一致

### 1.1 ToA-SAG：`scale` 是 0.01，**不是 0**

**代码**（`tessera_pan.py` line 95）：

```python
self.scale = nn.Parameter(torch.full((1,), 0.01))
```

**文档**（`docs/tessera_pan.md` line 33-34）：

> **`scale = 0` initially, so `out = x`. The new branch is dead at epoch 0.**

**事实**：epoch 0 输出是 `x + 0.01 × sum_k anchor_k × affinity_k`，其中 `anchor_k = Linear(text.mean)` 和 `affinity_k = softmax(conv(x))` 都是随机初始化后的非零张量。所以**实际不是 identity**。

**技术判断**：从优化器角度看，`scale=0.01` 比 `scale=0` 有一个微小但真实的好处 —— `scale` 自己能收到梯度（因为它乘了一个非零量）。但前提是其余参数也是非零；如果其他都随机 init，那么：

- `scale=0` 路径：`∂L/∂scale = 0`（乘的量就是 0），所有 epoch `scale` 永远不更新；后续它要从 0 跳出来，会带动周围已经适应"identity 分支"的权重发生不连续跳跃
- `scale=0.01` 路径：`scale` 从一开始就在接收梯度信号，与其他参数同步演化

**所以作者的逻辑是对的，但代价是"epoch 0 不再是 bit-identical"**。

**裁决**：

| 选项 | 含义 | 我建议 |
|---|---|---|
| A. 保留 `scale=0.01` | epoch 0 输出 = `x + 1% 随机扰动` | **推荐** —— 训练稳定性优先 |
| B. 改回 `scale=0` | epoch 0 输出 = `x`（bit-identical ✓） | 不推荐 —— 会重蹈 epoch-1 漂移覆辙 |
| C. 把 `scale` 改成 `0` 但加 warmup schedule | 前 100 iter 用 identity，后面线性增长到 0.01 | 折中方案 —— 改动量比 B 大但鲁棒性最好 |

**默认建议：A**，但**必须把文档改成"near-identity at epoch 0, with ~1% relative deviation"**，并明确放弃"bit-identical"这个说法。

### 1.2 CMB：`scale` 是 0.01，**且 gate 是 0**

**代码**（line 137-144）：

```python
self.gate_low = nn.Linear(text_dim, mid_a)
self.gate_high = nn.Linear(text_dim, mid_b)
for m in [self.gate_low, self.gate_high]:
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
self.scale = nn.Parameter(torch.full((2,), 0.01))
```

**事实**：
- `gate_low(text.mean)` 输出全 0
- `sigmoid(0) = 0.5`
- `g_a * a_mid = 0.5 × a_mid`（**非零**）
- `out_a = feat_a + 0.01 × fuse_low([0.5 × a_mid, ctx_a])`
- `ctx_a = high_to_low(feat_b)` 是 `feat_b` 的随机 conv 投影，**非零**

**所以 CMB 在 epoch 0 也不是 identity**。比 ToA-SAG 更糟 —— 它还多了一个 0.5 缩放因子，会让 `loss_cls` 一开始就面对一个有偏的特征分布。

**裁决**：

| 选项 | 含义 | 我建议 |
|---|---|---|
| A. 保留当前 | epoch 0 输出 ≠ identity | 与 ToA-SAG 同样理由 |
| B. `gate_low.weight/bias = -large_const` 让 sigmoid → 0 | 真正让乘性门变成 0 | **推荐** —— 比如 `weight = -10, bias = +10`，sigmoid → 0.000045，能保持 gradient flowing 但乘积接近 0 |
| C. 完全不要乘性门 | 让 gate 退化为加性 bias | 不推荐 —— 弱化了文本门控的语义 |

**默认建议：B**。把 gate 改成"几乎为 0 但能收梯度"的形式，保留 ToA-SAG 的 `scale=0.01`，文档统一说"near-identity with ~0.1% deviation"。

### 1.3 VLG-CSP：`txt_in` 用 `std=1e-3` 而不是 0

**代码**（line 257）：

```python
nn.init.normal_(self.txt_in.weight, mean=0.0, std=1e-3)
```

**事实**：`out_proj.weight = 0`，所以理论上 `delta = 0 × something = 0`，"看起来"是 identity。但：

- `txt_in(guide)` 输出 ≈ `std=1e-3 × guide`（非零）
- 1 层 TransformerEncoderLayer：自注意力 `QK^T/√d × V` → `1e-3² × sqrt(L)` 量级
- `LayerNorm` 会**重新归一化**这个量级，输出仍然是 ~常数级别
- `out_proj(z_pool)` 因为 `out_proj.weight=0` 严格为 0，所以最终 `delta = 0` ✓

**判定**：这一处实际是 bit-identical 的 ✓。但是 `txt_in=1e-3` 而不是 0 的理由**应该写进文档**：

> 在 epoch 0 之后，如果直接让 `txt_in.weight = 0`，那么 `out_proj` 永远收不到梯度（因为上游是 0）。所以 `txt_in` 故意用微小非零初始化，使得 `out_proj` 在 SGD 第一步就能拿到一个**可观测但小到不影响 cls 对齐**的梯度信号。

**裁决**：

| 选项 | 含义 | 我建议 |
|---|---|---|
| A. 保留 `std=1e-3` | epoch 0 bit-identical ✓，但 `out_proj` 第一步就能收梯度 | **推荐** |
| B. 改为 `std=0`，并给 `out_proj` 一个外生的初始化 bias 信号 | 复杂化但更纯净 | 不必要 |

**默认建议：A**，并在 `docs/tessera_pan.md` 的 VLG-CSP 章节补上这一段解释。

### 1.4 TIA：`scale=0.01`、`out` 全 0

**代码**（line 330-336）：

```python
self.out = nn.Linear(embed_channels, text_channels)
nn.init.zeros_(self.out.weight)
nn.init.zeros_(self.out.bias)
self.scale = nn.Parameter(torch.full((1,), 0.01))
```

**事实**：
- `delta = out(v_msg)`，因为 `out.weight=out.bias=0`，所以 `delta=0`
- `text + 0.01 × 0 = text` ✓

**判定**：这一处 epoch 0 是 bit-identical 的 ✓，且与 ToA-SAG 一致（都用 `scale=0.01` + 内部全零 init 形成"近 identity"）。

**裁决**：

| 选项 | 含义 | 我建议 |
|---|---|---|
| A. 保留当前 | epoch 0 bit-identical，scale 立刻可学 | **推荐** |

**默认建议：A**。

### 1.5 总结：四模块的初始化"理想态"对齐

| 模块 | 当前 | 推荐改 | 改后文档怎么写 |
|---|---|---|---|
| ToA-SAG | `scale=0.01`，anchor 随机 | 保持 | "near-identity, ~1% relative deviation" |
| CMB | `scale=0.01`，gate=0 但 sigmoid→0.5 | 改 gate 为 -10/+10 | "near-identity, ~0.1% relative deviation" |
| VLG-CSP | `txt_in=1e-3`，`out_proj=0` | 保持 | "bit-identical at epoch 0" |
| TIA | `scale=0.01`，`out=0` | 保持 | "bit-identical at epoch 0" |

**为什么不统一所有模块**：

- ToA-SAG / CMB / TIA 都需要 `scale` 参数能学，而 `scale` 乘的内部量不能全 0（否则梯度为 0）
- VLG-CSP 的 `out_proj` 已经有"内部全零 + 外部非零"的解耦，所以可以做到严格 bit-identical

所以**模块间的不一致是有理由的**，但目前文档没说清楚。**只改文档、不改代码**就能解决大部分理解成本。

---

## 2. `load_state_dict` 原地重写 —— 脆弱的黑魔法

### 2.1 现状

`TesseraPAN._load_from_state_dict` 直接 mutate `state_dict`：

```python
for k in list(state_dict.keys()):
    new_k = k
    for old, new in self._KEY_REMAP:
        new_k = new_k.replace(old, new)
    if new_k != k:
        state_dict[new_k] = state_dict.pop(k)
return super()._load_from_state_dict(
    state_dict, prefix, local_metadata, ...)
```

### 2.2 风险

| 风险 | 概率 | 后果 |
|---|---|---|
| mmengine 升级后 loader 实现改成 deepcopy | 中 | remap 静默失效，所有新参数随机 init |
| 用户调用 `model.load_state_dict(strict=True)` | 低 | 直接抛错（"missing keys"） |
| 训练过程中 EMA / optimizer 加载 | 中 | EMA 内部重新调 load_state_dict，可能传错 prefix |

### 2.3 推荐改法

mmengine 官方支持 `Module._register_load_state_dict_pre_hook(hook)`，这个 hook 在递归之前调用，**不会影响**后续的 child recursion。

```python
def __init__(self, ...):
    super().__init__(...)
    self._register_load_state_dict_pre_hook(self._remap_hook)

@staticmethod
def _remap_hook(state_dict, prefix, local_metadata, strict,
                missing_keys, unexpected_keys, error_msgs):
    # 在原地写一份新的、prefix-aware 的 key map，return False 表示
    # 不要跳过默认的 load 流程
    for k in list(state_dict.keys()):
        new_k = k
        for old, new in TesseraPAN._KEY_REMAP:
            new_k = new_k.replace(old, new)
        if new_k != k:
            state_dict[new_k] = state_dict.pop(k)
```

**裁决**：

| 选项 | 含义 | 我建议 |
|---|---|---|
| A. 保持现状 | 依赖 mmengine 内部递归行为 | 不推荐 |
| B. 改成 `_register_load_state_dict_pre_hook` | 官方支持的方式，更鲁棒 | **推荐** |

**默认建议：B**，但改完后必须用 `validate_tessera_pan.py` 验证三检查依然 PASS。

---

## 3. `loss_cls` epoch-1 漂移的根因

### 3.1 现象

`v2_l_tessera_pan_50k_50ep_1gpu.py` 第一次 run 的日志：

```
epoch 0 → loss_cls ~8.5
epoch 1 → loss_cls ~3.4  (下降，符合预期)
epoch 2 → loss_cls ~4.5  (反弹!)
epoch 3 → loss_cls ~4.4  (持续高位)
```

而 BiTLPAN 的 `epoch_25.pth` 评估日志显示 `loss_cls` 在 epoch 1-25 单调下降到 ~2.1。

### 3.2 根因

TesseraPAN 的 4 个新模块在 epoch 0 不是"严格的 identity"，而是"近 identity"：

- `text_feat` 经过 ToA-SAG 加上 `0.01 × anchor_proj(text) × softmax(visual_to_anchor(x))`
- 经过 CMB 加上 `0.01 × fuse_low([0.5 × a_mid, ctx_a])`
- 经过 TIA 加上 `0.01 × 0 = 0` ✓（这一个确实是 0）

cls contrast head 用的文本特征是 TesseraPAN 输出后的 `enhanced_txt`。前 1-2 epoch：

1. 视觉分支适应"加扰动后的特征"，cls 对齐权重被迫重新调整 → `loss_cls` 先降后升
2. CMB 的 `gate_low/gate_high` 权重从 0 开始学，sigmoid 偏离 0.5 → 加性扰动量级变化
3. ToA-SAG 的 `scale=0.01` 在反向传播时变成 ~`0.01 × grad(cls_logit) × anchor × affinity`，**梯度流过这条路径**让它开始增长

也就是说：`loss_cls` 的 epoch-1 反弹不是 bug，是"模块在以正确的方式激活"。问题是它**和 EMA / scheduler 撞在一起**，产生了尖刺。

### 3.3 推荐改法

| 选项 | 含义 | 改动量 |
|---|---|---|
| A. lr_mult 全部压到 0.01（已经是 v2 当前的策略） | 减慢新模块激活速度 | 已在 v2 中 |
| B. 给 4 个新模块加 5 epoch warmup（前 5 epoch `lr_mult=0`，5 epoch 后线性到 1.0） | 给视觉分支先稳定 | 中等 |
| C. 把 CMB 的 gate 改成 -10/+10（见 1.2 推荐改法） | 让 epoch 0 真的更接近 identity | 小 |
| D. 全部一起做 | 推荐方案 | 较大 |

**裁决**：**D** 是推荐方案。

- 1.2 节的 gate fix 把 CMB 的扰动从 ~1% 降到 ~0.1%
- B 方案的 warmup 让前 5 epoch 完全不动新模块权重
- A 方案的 lr_mult=0.01 保留

---

## 4. mmengine registry 冲突

### 4.1 现状

`maeovd/models/__init__.py` 只导出 `BiTLPAN`：

```python
from .necks import BiTLPAN  # noqa: F401
__all__ = ["BiTLPAN"]
```

但 `maeovd/models/necks/__init__.py` 同时导出两者：

```python
from .bitl_pan import BiTLPAN, BiTLPANCore, IRIP, TSSG
from .tessera_pan import TesseraPAN, ToASAG, CMB, VLGCSP, TIA
```

### 4.2 风险

mmengine 的 `MODELS` registry 是**模块全局**的。如果两个 config 的 `custom_imports` 都触发 import，**后注册的把先注册的覆盖**。这意味着：

- 如果用 v2 baseline config，但 `custom_imports` 顺序错了，TesseraPAN 类可能被覆盖成别的（不常见但理论可能）
- 测试时如果 `custom_imports` 漏了 `maeovd.models.necks.tessera_pan`，`cfg.model.neck.type = 'TesseraPAN'` 会直接 raise "Class TesseraPAN is not in the registry"

### 4.3 推荐改法

`maeovd/models/__init__.py` 应该一次性把两个都导出：

```python
from .necks import BiTLPAN, TesseraPAN  # noqa: F401
from .necks import BiTLPANCore, IRIP, TSSG
from .necks import ToASAG, CMB, VLGCSP, TIA

__all__ = [
    "BiTLPAN", "BiTLPANCore", "IRIP", "TSSG",
    "TesseraPAN", "ToASAG", "CMB", "VLGCSP", "TIA",
]
```

这样 `maeovd.models` 这个顶层模块被 import 时，两个 neck 类都会进 registry。`custom_imports = ['maeovd.models.necks.tessera_pan']` 这种写法依然兼容。

**裁决**：

| 选项 | 含义 | 我建议 |
|---|---|---|
| A. 保持现状（依赖 `custom_imports` 显式 import） | 当前行为 | 不推荐 —— 太脆弱 |
| B. 在 `maeovd/models/__init__.py` 一次性导出两个 neck | 干净 | **推荐** |

**默认建议：B**，1 行代码修改。

---

## 5. epoch checkpoint 落地问题

### 5.1 现状

`v2_l_tessera_pan_50k_50ep_1gpu.py`（原版）的 `default_hooks.checkpoint.interval = 5`：

```python
default_hooks = dict(
    checkpoint=dict(
        interval=save_epoch_intervals,   # = 5
        max_keep_ckpts=3,
        save_best='auto',
        type='CheckpointHook'),
)
```

但 `train_cfg.val_interval = 2147483647`（实际是 `int.max`，永不验证），`close_mosaic_epochs = 10`，`max_epochs = 50`。在 epoch 1 阶段没有 val，所以 checkpoint 也不会被保存。

**等等** —— `CheckpointHook.interval=5` 表示**每 5 个 epoch 保存一次**，不是只跟 val 走。所以 epoch 5 应该会存。但训练在 epoch 1 ~ iter 11300 / 25000 时挂了，所以**根本没到 epoch 5**。

### 5.2 真正的问题

| 选项 | 含义 | 我建议 |
|---|---|---|
| A. 把 `interval` 改成 1 | 每 epoch 都存（占用 ~5 GB/epoch） | 浪费 |
| B. 把 `interval` 改成 2 | 每 2 epoch 存一次 | **推荐** |
| C. 改成按 iter 存（如每 5000 iter） | 不依赖 epoch | 灵活但 mmengine 不原生支持，需要 IterCheckpointHook |

**裁决**：B 配合 epoch 0 → epoch 1 的 warmup（见 3.3 推荐）就能保证：

- epoch 0 末存第一个 ckpt（即使没改进，至少有 fallback）
- epoch 1 末存第二个
- epoch 2 末存第三个
- 之后按 interval 滚动

**默认建议：B**，1 行代码修改。

---

## 6. 2026-07 历史裁决清单（已被当前实现与第 7--10 节取代）

| # | 问题 | 默认建议 | 改动量 | 状态 |
|---|---|---|---|---|
| 1.1 | ToA-SAG `scale=0.01` vs 文档声称 `scale=0` | 改文档 + 保持代码 | 文档 | ✓ Done |
| 1.2 | CMB gate 初始化使 epoch 0 不严格为 identity | gate 改 -10/+10 | 2 行 | ✓ Done |
| 1.3 | VLG-CSP `txt_in=1e-3` 缺解释 | 补文档 | 文档 | ✓ Done |
| 1.4 | TIA `scale=0.01` 解释清楚即可 | 补文档 | 文档 | ✓ Done |
| 2 | `load_state_dict` 原地重写脆弱 | 改 `_register_load_state_dict_pre_hook` | ~30 行 | ✓ Done |
| 3 | epoch-1 `loss_cls` 漂移 | 1.2 fix + 5-epoch warmup + 保留 lr_mult=0.01 | 中等 | ✓ Done |
| 4 | registry 冲突 | 顶层 `__init__` 同时导出 | 1 行 | ✓ Done |
| 5 | checkpoint 间隔 5 太大 | 改成 2 | 1 行 | ✓ Done |

### 实施清单（落地文件）

| 文件 | 改动 |
|---|---|
| `maeovd/models/necks/tessera_pan.py` | CMB gate init、pre-hook 注册、删除 `_load_from_state_dict` 原地 mutation |
| `maeovd/models/__init__.py` | 同时导出 `BiTLPAN` 和 `TesseraPAN` 及其子模块 |
| `maeovd/engine_hooks/paramwise_warmup.py` (新增) | `TesseraParamwiseWarmup` hook |
| `maeovd/engine_hooks/__init__.py` (新增) | 导出 hook |
| `configs/pretrain/v2_l_tessera_pan_50k_50ep_2gpu.py` | `custom_imports` 加 `engine_hooks`，`save_epoch_intervals=2`，新增 `custom_hooks=[TesseraParamwiseWarmup]` |
| `configs/test/v2_l_lvis_minival_tessera_test.py` | `custom_imports` 加 `engine_hooks`（便于 hook 被 import 时不报错） |
| `docs/tessera_pan.md` | 全部"bit-identical"改为"near-identity with bounded deviation"；新增"Epoch-0 deviation budget"小节 |

### 2026-07 历史验证状态

- [x] `tests/validate_tessera_pan.py`：240 个共享 neck tensors 精确迁移，
  三尺度初始输出逐元素一致，两步优化覆盖四模块梯度边界。
- [x] 标签对齐的 Objects365 v1 成对 100-iter smoke：两组 checkpoint、
  held-out 检测和 BN/权重/模块活性报告均已落盘。
- [x] 自动审计旧标签协议并作废旧 AP；新 manifest 固定 source hash、prompt
  hash、seed、拆分和类别顺序。
- [x] 在开发集完成模块归因并锁定候选超参数；六指标与 RepVL 持平。
- [x] 在未参与调参的 image-disjoint v1 审计集复核；五项低 0.001，失败。
- [ ] 运行固定预算的完整 Objects365/LVIS 对照与 forward-only 效率测试。

---

## 7. 2026-08-13 标签对齐 smoke 的最终裁决

### 7.1 为什么旧 smoke 全部作废

旧数据一方面使用简称 categories，导致 `Objects365V1Dataset` 只能按名称
解析 350/365 个 IDs 并压缩 label；另一方面又把 Objects365 v2 的 annotation
IDs 配上 v1 categories 表。框、类别名与 prompt 因而语义错位。旧目录
`work_dirs/tessera_pan_smoke*` 中的检测数字不能用于判断任何 neck。

新协议只从已校验的 `butian_obj_val_v1only.json` 抽样，100 张 adaptation
图与 606 张 held-out 图在 image ID 和 file name 上均无重叠，categories 为
`1..365`，名称逐项等于 v1 prompt。输入恢复到 checkpoint 对应的 1280，
两组共同训练 `cls_contrasts`，Tessera 只额外训练四模块。

### 7.2 成对结果

| Run | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| Initial RepVL/Tessera | 0.382 | 0.493 | 0.419 | 0.290 | 0.426 | 0.521 |
| Fine-tuned RepVL | 0.383 | 0.493 | 0.419 | 0.290 | 0.426 | 0.522 |
| Fine-tuned Tessera | 0.383 | 0.492 | 0.420 | 0.290 | 0.425 | 0.522 |

完整性门槛全部通过：两组 312 个 BN buffers 均未变化；两组继承权重都只有
12 个共同 `cls_contrasts` tensors 改变；Tessera 的 115 个新增 tensors 均归属
四模块；四模块均有有限非零梯度并发生参数更新。

性能门槛未全部通过：Tessera 总 AP 与 RepVL 持平、AP75 高 0.001，但 AP50
和 APm 各低 0.001，且这两项也低于 initial。按事先约定的“六项均不低于
RepVL 且均不低于 initial”，裁决为 **strict smoke gate failed**。

### 7.3 当前设计决定

1. 保留 TesseraPAN 为实验候选，不能切换默认 neck，也不能在论文中写成已
   证实的精度改进。
2. 当前 606 图结果只能作为开发诊断。任何后续模块选择或 LR 调整都必须在
   一个额外 image-disjoint 审计集上复核，避免对已观察指标做事后拟合。
3. 即使短 smoke 通过，也只能进入完整 Objects365/LVIS 固定预算对照；不能
   由 100 iterations 外推论文级替代结论。
4. Tessera 增加多条注意力与跨尺度路径，孤立 shape probe 曾出现约 3--8x
   neck-side slowdown。正式替代还必须给出同硬件 forward-only latency/FPS，
   不能把共享 GPU 上含数据与后处理的 test-loop 时间当作效率证据。

## 8. 2026-08-14 锁定候选与 image-disjoint 审计

开发集归因表明：旧 additive VLG 残差导致 AP50/APm 回退；将门改到整个
CSP 输出后仍损伤 AP；只关闭 VLG 后 APl 仍低 0.001，而同时关闭 VLG+TIA
才恢复 RepVL，定位到 TIA 的固定 `scale=0.01` 启动。最终锁定候选把 VLG
门限制在继承的 language-attention slice 内，并把 TIA 改为零 scale、小非零
输出支路。候选四模块均 active，BN 和 checkpoint 边界审计通过。

| Split / Run | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| Development RepVL | 0.383 | 0.493 | 0.419 | 0.290 | 0.426 | 0.522 |
| Development locked Tessera | 0.383 | 0.493 | 0.419 | 0.290 | 0.426 | 0.522 |
| Audit RepVL | 0.405 | 0.516 | 0.443 | 0.325 | 0.440 | 0.562 |
| Audit locked Tessera | 0.404 | 0.515 | 0.442 | 0.325 | 0.439 | 0.561 |

审计集含 606 图、9,943 个有效 instances，与 adaptation/development 两组
在 image ID 和 file name 上均无交集。锁定后只评测一次；除 APs 外五项各低
0.001，`work_dirs/tessera_pan_release/evidence/historical_audit1_metric_audit.json` 的裁决为
**paired audit gate failed**。该 split 从此只能用于报告，不能继续调参。

## 9. 预注册的 4k 全模型方向性 probe

为避免继续在已观察的 606 图开发集或 audit1 上调参，新增第四个固定 split
`audit2_annotations.json`：606 图、10,043 个 model-valid instances，与前三组
在 image ID 和 file name 上均无交集。两臂 `iter_4000.pth` 都存在后，运行器
先创建不可逆的 `audit2_consumed.lock`，再各评测一次；该流程现已完成，audit2
不能再次用于调参或重跑。

两臂配置为
`repvl_pan_obj365_full_probe_4k.py` 与
`tessera_pan_obj365_full_probe_4k.py`，共享完整本地 Objects365 v1 train、官方
1280 stage-1 Mosaic/RandomAffine 数据流、official v2-L 1280 checkpoint、batch 1、
seed 3407、4,000 iterations、FP32、`6.25e-5` base LR 和前 1,000 iter 线性
warmup。继承的 339 个可训练 tensors 在两臂同 LR；Tessera 仅 115 个新增
tensors 取 `0.01x`。两臂均成功完成 4,000 iter；Tessera 的 ToA-SAG、CMB、
VLG-CSP、TIA 均报告为 active 且梯度有限。预注册裁决为六个 COCO bbox 指标
均不低于 RepVL，结果如下：

| Audit2 run | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| RepVL, iter 4000 | 0.039 | 0.052 | 0.041 | 0.029 | 0.060 | 0.094 |
| Tessera, iter 4000 | 0.052 | 0.068 | 0.057 | 0.032 | 0.081 | 0.116 |
| Tessera - RepVL | +0.013 | +0.016 | +0.016 | +0.003 | +0.021 | +0.022 |

六项均通过，`work_dirs/tessera_pan_release/evidence/metric_audit2.json` 的裁决为
**paired audit gate passed**。这是短预算完整模型训练下的方向性正证据；它不
推翻 audit1 的失败，不足以替代后续固定预算、多 seed 的 Objects365/LVIS 与
forward-only 效率评测，也不能据此宣称 Tessera 已可替换 RepVL。

## 10. 待运行的稳定替代验证

4k 全模型 probe 的绝对 AP 与修正后的短 smoke 相差一个数量级，因而不能把
audit2 中 Tessera 相对 RepVL 的短预算胜出解释为有效检测替代。当前代码已准备
但尚未预注册或启动如下稳定路径：

1. 先在新的、可重复使用的 `development2` 上分别评测官方初始权重、4k RepVL
   和 4k Tessera。只有两条 4k 曲线都在六项指标上低于初始权重且 AP 绝对下降
   至少 0.05，才确认“全模型更新稳定性失败”这一诊断；该判据由
   `tools/audit_tessera_replacement_diagnostics.py` 固定。
2. 确认后，同时使用 Objects365 的
   `repvl_pan_obj365_replacement_frozen_10k.py` /
   `tessera_pan_obj365_replacement_frozen_10k.py` 与 LVIS 的
   `repvl_pan_lvis_replacement_frozen_10k.py` /
   `tessera_pan_lvis_replacement_frozen_10k.py`。每个数据域内两臂共享完整训练集、
   官方 checkpoint、batch 1、10k iter、1k warmup、共同 `cls_contrasts` 学习率
   和 frozen BN；继承 detector tensor 的学习率为零，Tessera 仅开放同一组
   115 个自有 tensor。旧 LVIS config 中的宽泛 `out_proj` 等 optimizer 匹配
   不进入本协议。
3. 三个 seed、四个配置、两套训练/评测标注、LVIS 1,203 类 prompt、官方权重、
   工具脚本和 12 个期望 checkpoint 路径均在训练前写入不可覆写 manifest。
   Objects365 train 与 `audit3`、LVIS train 与 minival 的 image ID/file name
   边界分别固定；LVIS minival 是既有标准 benchmark，不冒充全局未观察 split。
4. 12 个 checkpoint、冻结边界审计和六份 Tessera 四模块活性报告完成后，先在
   `development2` 做 Objects365 forward-only 对照、在 LVIS train 做 1,203 类
   forward-only 对照。二者均不能读取最终评测标注。全部完成后才能创建同时
   消费 Objects365 `audit3` 与 LVIS minival 的单一不可逆 lock。
5. 两域分别只评测官方初始、三个 RepVL 和三个 Tessera。Objects365 门覆盖六项
   COCO bbox 指标；LVIS 门覆盖 AP/AP50/AP75/APs/APm/APl/APr/APc/APf 九项。
   每个 Tessera seed、跨 seed 均值和 paired-bootstrap 下界均不得低于同 seed
   RepVL 与官方初始。总裁决要求两个精度门都通过且两份 forward-only
   latency/FPS/memory 报告完整；效率只做透明披露，不事后发明通过阈值。

`audit3_annotations.json` 已被锁定候选与 RepVL control 的一次性配对测量消费，
证据位于 `work_dirs/tessera_pan_finetune_recovery/release/`。因此它不能再作为
未来多 seed 正式流程的 untouched final gate；最终 manifest、共享 audit lock 和
12 个 checkpoint 仍不存在，正式流程需要新的 held-out split 或显式重新注册。
当前结果证明候选在两个 benchmark 上达到 RepVL 水平，但不构成正式替代结论；
外部 PTT 文档也必须继续保持“Tessera 尚未证实可替代”的表述，直到新的流程实际
完成并通过审计。
