# MAE-OVD vs YOLO-World 开放词汇目标检测架构深度对比报告

> 本报告基于对两个项目源码的逐模块分析，覆盖：`/mnt/sdc/V4R/GZC/workspace/code/MAE-OVD` 和 `/mnt/sdc/V4R/GZC/workspace/code/YOLO-World`  
> 代码引用格式：`path/to/file.py:L行号`

---

## 一、Backbone（主干网络）

### 1.1 MAE-OVD 的 Backbone

MAE-OVD 的 backbone 策略是**组合式**的，支持两种模式：

#### 模式 A：轻量级 backbone（`LightweightEncoder`）
定义于 `maeovd/models/backbone/lightweight_encoder.py`，输出固定三尺度 `[64, 128, 256]` 通道。代码中未找到此文件的完整内容，但从 `bitl_pan.py` 的调用方式可知其接口为 `forward(x) -> [F3, F4, F5]`。

#### 模式 B：YOLO-World backbone（`YOLOWorldImageBackbone`）
定义于 `maeovd/models/backbone/yolo_world_backbone.py:L29`：

```python
class YOLOWorldImageBackbone(nn.Module):
    def __init__(self, ..., out_channels=(256, 512, 512)):
        from mmyolo.models.backbones.csp_darknet import YOLOv8CSPDarknet
        self.backbone = YOLOv8CSPDarknet(
            arch=arch,                          # P5
            last_stage_out_channels=1024,        # v2-l: 1024
            deepen_factor=0.33, widen_factor=0.5, # v2-s 参数
            out_indices=(2, 3, 4),             # P3, P4, P5
            norm_cfg=dict(type="BN", momentum=0.03, eps=0.001),
            act_cfg=dict(type="SiLU", inplace=True),
        )
```

从 YOLO-World checkpoint 的 `backbone.image_model.*` 前缀加载权重（`yolo_world_backbone.py:L90-L110`）。**Backbone 默认冻结**（`frozen=True`），仅在需要微调时打开。

#### 预训练策略
MAE-OVD 的预训练包含一个**辅助 MAE 分支**（`mae_mode="vit_mae"`），使用预训练的 **ViT-Base MAE encoder**（`mae_pretrain_vit_base.pth`），定义于 `maeovd/models/mae/vit_mae.py:L137-L297`：

```python
class ViTEncoder(nn.Module):
    # patch_embed: Conv2d(3, 768, kernel=16, stride=16)
    # 12 个 Block (dim=768, heads=12, mlp_ratio=4)
    # norm: LayerNorm(768)
    # cls_token + pos_embed (可插值到任意图像尺寸)
```

ViT-MAE encoder 与 YOLO-World backbone **独立并行运行**。训练配置（`configs/pretrain/bitl_ifsd_obj365.py:L130-L163`）显示：MAE 分支以 `mae_prob_branch=0.35` 概率激活，MAE λ 从 0.1 warmup 到 0.2，图像尺寸 224×224（`mae_vit_img_size=224`），mask ratio 0.4。

### 1.2 YOLO-World 的 Backbone

YOLO-World 统一使用 **YOLOv8CSPDarknet**（`third_party/mmyolo/mmyolo/models/backbones/csp_darknet.py:L158-L299`），具体架构：

```python
class YOLOv8CSPDarknet(BaseBackbone):
    # arch_settings P5: 
    # [[64, 128, 3, True, False],   # Stage1: stride=2, CSP(3 blocks)
    #  [128, 256, 6, True, False],  # Stage2: stride=4, CSP(6 blocks)  
    #  [256, 512, 6, True, False],  # Stage3: stride=8, CSP(6 blocks) → F3
    #  [512, None, 3, True, True]]  # Stage4: stride=16, CSP(3)+SPPF → F4
    #                                      Stage5: stride=32, 最终 P5 特征
```

out_indices=(2,3,4) 输出 P3/P4/P5 三尺度，widen_factor 决定通道宽度（v2-l=1.0，v2-s=0.5）。**Stem** 为 Conv(k=3, s=2, p=1)，**CSPLayer** 使用 `CSPLayerWithTwoConv`（`csp_darknet.py:L272`），最后一级含 SPPF 模块。

在 YOLO-World 的 `MultiModalYOLOBackbone`（`yolo_world/models/backbones/mm_backbone.py:L179-L236`）中，image_model 即 YOLOv8CSPDarknet，text_model 为 CLIP text encoder，两者**统一包装**在同一个 backbone 模块中，forward 时同时输出 image features 和 text features。

### 1.3 根本架构差异

| 维度 | MAE-OVD | YOLO-World |
|------|---------|------------|
| **架构类型** | **双路并行**：CNN (YOLOv8CSPDarknet) + ViT (ViT-Base MAE encoder) | **单路 CNN**：仅 YOLOv8CSPDarknet |
| **特征表示** | patch token (ViT 输出 768-dim) + 多尺度 CNN 特征 | 多尺度 CNN 特征 (P3/P4/P5) |
| **预训练方式** | ImageNet MAE pretrain (ViT) + YOLO-World pretrain (CNN) | 自身多阶段预训练（Objects365 + GQA + Flickr） |
| **MAE 辅助** | **有**：独立的 ViT-MAE encoder + MAE decoder 辅助分支 | **有**：可选 MAE decoder 分支（`mae_branch`），作用于 backbone 输出的 P5 |
| **CNN backbone 是否冻结** | 可选冻结（`backbone_frozen=True` 默认） | 训练时正常更新 |

**核心差异**：MAE-OVD 在预训练阶段引入了**独立的 ViT-MAE encoder**来提供额外的自监督信号，这是 YOLO-World 预训练流程中所没有的。MAE-OVD 论文认为 ViT-MAE 的预训练能帮助 backbone 学习更丰富的视觉表征。

---

## 二、Neck / FPN / PAN

### 2.1 MAE-OVD：BiTL-PAN + IR-IP

MAE-OVD 使用 **BiTL-PAN**（Bidirectional Text-guided Light PAN），定义于 `maeovd/models/bitl_pan/bitl_pan.py:L18-L69`：

```python
class BiTLPAN(nn.Module):
    # in_channels=(64, 128, 256) 或 (256, 512, 512) for v2-l
    # text_dim=256
    def __init__(self, in_channels=(64, 128, 256), text_dim=256):
        self.ir_ip = IRIP(feat_channels=c5, text_dim=text_dim)
        # Top-down: F5→F4→F3
        self.td_ssg_5 = TSSG(c_i=c5, c_j=c5, text_dim=text_dim)
        self.td_ssg_4 = TSSG(c_i=c4, c_j=c5, text_dim=text_dim)
        self.td_ssg_3 = TSSG(c_i=c3, c_j=c4, text_dim=text_dim)
        # Bottom-up: F3→F4→F5
        self.bu_ssg_4 = TSSG(c_i=c4, c_j=c3, text_dim=text_dim)
        self.bu_ssg_5 = TSSG(c_i=c5, c_j=c4, text_dim=text_dim)
```

**IR-IP（Instance-Refined Implicit Prompting）**（`maeovd/models/bitl_pan/ir_ip.py:L18-L88`）是 BiTL-PAN 的核心入口：

```python
class IRIP(nn.Module):
    # 公式(4): v̄ = GAP(F₃)
    # 公式(5): v̄' = Linear(v̄)
    # 公式(6): Y = LayerNorm(Att(y, v̄', v̄')) ⊕ y
    #         F'_3 = Broadcast(v̄ ⊗ Linear(y))
    def forward(self, f3, y):
        v_bar = self.gap(f3)                    # 全局平均池化
        v_bar_proj = self.k_proj(v_bar)         # 投影
        q = self.q_proj(y)                      # Q = text
        attn_score = torch.sum(q * v_bar_proj, dim=1, keepdim=True) * self.scale
        v_attended = attn_score * v_bar_proj
        Y = self.layer_norm(self.feat_to_text(v_attended) + y)  # 精炼文本嵌入
        y_feat = self.y_to_feat(y)              # (B, C3)
        f3_prime = (v_bar * y_feat).view(B, C3, 1, 1).expand(B, C3, H3, W3)  # 广播式融合
        return Y, f3_prime
```

**T-SSG（Text-guided Spatial-Semantic Gating）**（`maeovd/models/bitl_pan/t_ssg.py:L17-L73`）：

```python
class TSSG(nn.Module):
    # 公式(7): C̃_ij = [F_i; F_j]（通道拼接）
    # 公式(8): γ = Linear(Y)（文本引导通道权重）
    # 公式(9): M_ij = σ(γ ⊗ Conv1×1(C̃_ij))
    # 公式(10): F^y_i = (C̃_ij ⊗ M_ij) ⊕ Conv1×1(C̃_ij)
    def forward(self, f_i, f_j, y):
        f_j = F.interpolate(f_j, size=(H, W), mode="bilinear", align_corners=False)
        cat_f = torch.cat([f_i, f_j], dim=1)           # (B, c_i+c_j, H, W)
        gamma = self.channel_fc(y)                       # (B, c_i)
        gamma_expanded = self.gamma_expand(gamma)        # (B, c_i+c_j)
        m_ij = torch.sigmoid(self.spatial_conv(cat_f) * gamma_expanded.view(B,-1,1,1))
        gated = cat_f * m_ij
        residual = self.residual_proj(cat_f)            # → c_i
        out = gated[:, :self.c_i, :, :] + residual
        return out
```

**数据流**：`[F3, F4, F5]` → IR-IP(F5, y) → **Y** + **F5'** → TD F5 → TD F4 → TD F3 → BU F4 → BU F5 → 输出 `[F^y_3, F^y_4, F^y_5]`。**无 FPN 的 pyramid 降采样结构**，直接通过 T-SSG 的通道拼接 + 门控实现双向语义融合。

### 2.2 YOLO-World：YOLOWorldPAFPN

YOLO-World 使用 **YOLOWorldPAFPN**（`yolo_world/models/necks/yolo_world_pafpn.py:L15-L146`），继承自 YOLOv8PAFPN，在 PAN 基础上增加了**文本引导的注意力机制**：

```python
class YOLOWorldPAFPN(YOLOv8PAFPN):
    def __init__(self, ...,
                 guide_channels=512,    # text embedding dim
                 embed_channels=[128, 256, 256],  # for v2-l
                 num_heads=[4, 8, 8]):
        self.guide_channels = guide_channels
        self.embed_channels = embed_channels
        self.num_heads = num_heads
        # 使用 MaxSigmoidCSPLayerWithTwoConv（带文本引导注意力）
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv', ...)
```

**核心模块：MaxSigmoidAttnBlock**（`yolo_world/models/layers/yolo_bricks.py:L16-L97`）：

```python
class MaxSigmoidAttnBlock(nn.Module):
    def forward(self, x, guide):
        guide = self.guide_fc(guide)       # Linear(512→embed)
        guide = guide.reshape(B, -1, num_heads, head_channels)
        embed = self.embed_conv(x)         # Conv2d(c_in→embed)
        embed = embed.reshape(B, num_heads, head_channels, H, W)
        attn_weight = torch.einsum('bmchw,bnmc->bmhwn', embed, guide)
        attn_weight = attn_weight.max(dim=-1)[0]  # Max pooling over heads
        attn_weight = attn_weight.sigmoid() * scale
        x = self.project_conv(x)
        x = x.reshape(B, num_heads, -1, H, W) * attn_weight.unsqueeze(2)
        return x.reshape(B, -1, H, W)
```

**数据流**：`reduce_layers`（1×1 Conv 降维）→ **top-down path**（上采样 + MaxSigmoidCSPLayerWithTwoConv，接收 img_feat + txt_feat）→ **bottom-up path**（下采样 + 同样模块）→ **out_layers**（1×1 Conv 输出）。PAN 的上/下采样使用 bilinear interpolation（`align_corners=False`）。

### 2.3 Neck 对比总结

| 维度 | MAE-OVD (BiTL-PAN) | YOLO-World (PAFPN) |
|------|---------------------|--------------------|
| **架构类型** | 双向 PAN（TD + BU）| 双向 PAN（TD + BU）|
| **V→L 融合方式** | **T-SSG 门控**（Conv1×1 拼接 + 空间门 + 通道权重 γ） | **MaxSigmoidAttnBlock**（多头注意力 + Max pooling over heads） |
| **精炼文本嵌入** | **IR-IP**：GAP(F3) + Attention → Y，然后 Y 反向引导视觉特征 | PAN 中每层的 `guide_fc` 直接投影 text embed |
| **PAN block 类型** | T-SSG（独立设计，非 CSP） | MaxSigmoidCSPLayerWithTwoConv（基于 YOLOv8 CSPLayer） |
| **通道维度** | 保持不变（F3/F4/F5 各自通道数） | 先 reduce 到 embed_channels，再恢复 |
| **上/下采样** | `F.interpolate` bilinear | 继承 YOLOv8PAFPN（upsample_layers / downsample_layers） |

**本质差异**：MAE-OVD 的 BiTL-PAN 在 IR-IP 中**先用视觉特征精炼文本嵌入 Y**，再由 Y 通过 T-SSG 的 `γ = Linear(Y)` 控制通道权重——这是一个**粗粒度的文本引导门控**。YOLO-World 的 PAFPN 在**每个 CSP layer 中都引入文本引导的注意力**（`MaxSigmoidAttnBlock`），通过 `einsum` 在空间维度做点积注意力，是**细粒度的跨模态注意力**。

---

## 三、Head（检测头）

### 3.1 MAE-OVD：YOLOWorldDetHead（复用的 YOLO-World head）

MAE-OVD 直接复用 **YOLO-World 的检测头** `YOLOWorldHeadModule`（`yolo_world/models/dense_heads/yolo_world_head.py:L139-L282`），通过 `mmyolo.registry` 导入。

定义于 `maeovd/models/yolo_world_det_head.py:L260-L480` 的 `YOLOWorldDetHead` 封装了 `YOLOWorldHeadModule`：

```python
class YOLOWorldDetHead(nn.Module):
    def __init__(self, ..., head_in_channels=(256, 512, 512), widen_factor=0.5, reg_max=16):
        from yolo_world.models.dense_heads.yolo_world_head import YOLOWorldHeadModule
        self.head_module = YOLOWorldHeadModule(
            num_classes=num_classes,
            in_channels=list(head_in_channels),
            widen_factor=widen_factor,
            featmap_strides=[8, 16, 32],
            reg_max=reg_max,
            embed_dims=512,          # 文本对齐维度
            use_bn_head=True,        # BNContrastiveHead
            ...
        )
```

**关键设计：cls_preds 输出 embed_dims=512 维（与 num_classes 解耦）**，由 `BNContrastiveHead` 完成与文本嵌入的对比。MAE-OVD 代码中覆盖了 `cls_preds` 使其中间通道固定为 256（`yolo_world_det_head.py:L411-L453`），这是为兼容 v2-s 的低通道设计。

**训练模式**：MAE-OVD 的 Box Head 唯一支持 **dense prediction 模式**（`yolo_world_det_head.py:L1040-L1282` 的 `compute_loss_dense`）：
- 全图所有格点预测 cls + bbox + bbox_dist
- ATSS Assigner 做正负样本匹配
- Loss = **loss_cls (BCE)** + **loss_bbox (GIoU)** + **loss_dfl (CrossEntropy on DFL distribution)**

推理时通过 `predict()` 方法做 dense decode + batched NMS（`yolo_world_det_head.py:L633-L713`）。

### 3.2 YOLO-World：YOLOWorldHead / YOLOWorldHeadModule

定义于 `yolo_world/models/dense_heads/yolo_world_head.py:L138-L599`。

#### YOLOWorldHeadModule（`L138-L282`）

```python
class YOLOWorldHeadModule(YOLOv8HeadModule):
    # _init_layers: 每个尺度三层 conv + 1×1 conv
    # cls_preds[i]: Conv(in_ch→in_ch, k=3) → Conv(in_ch→in_ch, k=3) → Conv(in_ch→embed_dims, k=1)
    # reg_preds[i]: Conv(in_ch→reg_out_ch, k=3) → Conv(reg_out_ch→reg_out_ch, k=3) → Conv(reg_out_ch→4*reg_max, k=1)
    # reg_out_ch = max(16, in_channels[0]//4, reg_max*4)
    # cls_contrasts[i]: BNContrastiveHead(embed_dims)
```

**解耦头**（cls 和 reg 分支独立）。`embed_dims=512`（对应 CLIP text embedding 维度）。

#### BNContrastiveHead（`L69-L109`）

```python
class BNContrastiveHead(BaseModule):
    def forward(self, x, w):
        x = self.norm(x)                # BN on image feat
        w = F.normalize(w, dim=-1, p=2) # L2 norm on text feat
        x = torch.einsum('bchw,bkc->bkhw', x, w)  # (B,C,H,W) × (B,K,D) → (B,K,H,W)
        x = x * self.logit_scale.exp() + self.bias  # 可学温度系数
        return x
```

文本维度 K = `num_classes`（或 `num_test_classes`）。这是一个 **cosine 相似度**形式的分类头，image feat（BN 后）和 text feat（L2 归一化后）做矩阵乘法，等效于 cosine 相似度，再经可学温度 `logit_scale` 缩放。

#### YOLOWorldHead（`L343-L599`）

完整 head，包含 `loss()` 和 `predict_by_feat()` 方法。

**标签分配策略**（`yolo_world_head.py:L528-L542`）：

```python
# 前期使用 BatchATSSAssigner（self.initial_assigner），后期使用 BatchTaskAlignedAssigner（self.assigner）
# BatchATSSAssigner：基于 center distance + IoU threshold 选择 top-k candidates
# BatchTaskAlignedAssigner（TAL）：基于 alignment metric (IoU^α × score^β) 排序
```

YOLO-World v2 的默认配置使用 **BatchATSSAssigner**（`third_party/mmyolo/mmyolo/models/task_modules/assigners/batch_atss_assigner.py:L44-L240`），其核心逻辑：
1. 计算每个 GT 与所有 prior 的 IoU 和中心距离
2. 每层取 top-k=9 个候选 prior（最近中心距离）
3. 计算 `threshold = mean + std`（IoU 的统计量）
4. IoU > threshold 且 prior 中心在 GT 内 → 正样本

### 3.3 Head 对比总结

| 维度 | MAE-OVD | YOLO-World |
|------|---------|------------|
| **Head 类型** | YOLO-World 解耦 head（直接复用） | YOLO-World 解耦 head |
| **分类分支** | `cls_preds[i]` → BN → `cls_contrast` → sigmoid(logit) | 同左 |
| **回归分支** | `reg_preds[i]` → 4×reg_max DFL | 同左 |
| **reg_max** | 16（`yolo_world_det_head.py:L288`） | 16 |
| **文本-图像融合** | `einsum('bchw,bkc->bkhw')` + 可学温度 `logit_scale`（BNContrastiveHead） | 同 |
| **标签分配** | ATSS Assigner（自实现，`yolo_world_det_head.py:L132-L257`） | ATSS Assigner + TAL（可切换，YOLO-World v2 默认 ATSS） |
| **NMS** | `batched_nms`（`yolo_world_det_head.py:L700`） | `_bbox_post_process`（YOLOv8Head） |
| **Anchor 类型** | Anchor-free（per-location single prior） | Anchor-free |

---

## 四、开放词汇（OVD）相关模块

### 4.1 文本编码器

#### MAE-OVD

MAE-OVD 的文本编码器定义于 `maeovd/models/backbone/text_encoder.py:L8-L18`：

```python
class TextEncoder(nn.Module):
    def __init__(self, in_dim=512, out_dim=512):
        self.proj = nn.Linear(in_dim, out_dim)  # 仅做维度映射（CLIP 512 → 256）
        self.out_dim = out_dim
    def forward(self, x):
        return self.proj(x)
```

这是一个**极简的线性投影层**——文本编码完全依赖外部 CLIP 模型（`transformers.CLIPModel`），MAE-OVD 仅做维度对齐。训练脚本（`tools/train_pretrain.py:L105-L130`）中通过 `CLIPModel.from_pretrained` 加载本地 CLIP，文本经 tokenizer 后送入 CLIP text encoder 得到 512-dim embedding，再经 `TextEncoder` 投影到 256-dim（匹配 text_dim=256）。

**CLIP text encoder 是否冻结**：在 `train_pretrain.py` 中，CLIP model 以 `model.eval()` 加载，`requires_grad=False`，**始终冻结**。

#### YOLO-World

YOLO-World 的文本编码器定义于 `yolo_world/models/backbones/mm_backbone.py:L59-L125`：

```python
class HuggingCLIPLanguageBackbone(BaseModule):
    def __init__(self, model_name, frozen_modules=['all']):
        from transformers import CLIPTextModelWithProjection as CLIPTP
        self.model = CLIPTP.from_pretrained(model_name, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    def forward(self, text):
        text = self.tokenizer(text=text, return_tensors='pt', padding=True)
        txt_outputs = self.model(**text)
        txt_feats = txt_outputs.text_embeds
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)  # L2 norm
        return txt_feats  # (num_classes, 512)
```

`HuggingCLIPLanguageBackbone` 输出 **L2 归一化**的 512-dim text embeddings。在 `MultiModalYOLOBackbone`（`mm_backbone.py:L179-L236`）中，`forward` 同时返回 `(img_feats, txt_feats)`。

**冻结策略**：训练配置（`configs/pretrain/...1280ft.py:L34-L37`）中 `frozen_modules=['all']` 冻结全部 text model，CLIP 在训练阶段**不更新**。

### 4.2 视觉-语言融合

#### MAE-OVD 的 V-L 融合路径（多层级）

MAE-OVD 的 V-L 融合分布在**三个层级**：

**层级 1 — BiTL-PAN（`bitl_pan.py:L38-L69`）**：
- `IR-IP(F5, y)` → Y（精炼文本）+ F5'（视觉-文本融合特征）
- `TSSG` 中的 `γ = Linear(Y)` 控制通道门控权重，`M_ij = σ(γ ⊗ Conv1×1([F_i;F_j]))` 控制空间门

**层级 2 — IFSD（`imd/ifsd.py:L18-L70`）**：

```python
class ImplicitFeatureSemanticDistillation(nn.Module):
    # 输入：BiTL-PAN 输出 [F^y_3, F^y_4, F^y_5] + 文本嵌入 y
    # 输出：m_raw (B,1,G,G) 文本对齐响应图
    def forward(self, f1y, f2y, f3y, y):
        proj_feats = [proj(f) for f in [f1y,f2y,f3y]]  # → (B,proj_dim,...)
        proj_feats_up = [F.interpolate(p, size=(20,20), mode="bilinear") for p in proj_feats]
        f_fused = self.fusion_proj(torch.cat(proj_feats_up, dim=1))  # (B, proj_dim, 20, 20)
        y_proj = self.text_proj(y)  # (B, proj_dim)
        m_raw = torch.bmm(y_proj.unsqueeze(2), f_fused.view(B,C,-1)).view(B,1,20,20)  # 矩阵乘法
        m_a = torch.sigmoid(m_raw)  # 软掩码
        f_target = f_fused * m_a
        return m_raw, m_a, f_target
```

IFSD 计算的是**文本嵌入 y 与多尺度融合特征 f_fused 的余弦相似度**（bmm 矩阵乘法），输出 20×20 的响应图 m_raw，作为预训练阶段的 BCE loss target。

**层级 3 — Detection Head（`yolo_world_det_head.py`）**：
- 图像特征经 `cls_preds[i]` → BNContrastiveHead → 与文本嵌入做 einsum → sigmoid cls logit
- 文本投影层 `_txt_proj_for_det`：MAE-OVD 的 256-dim → 投影到 512-dim（`yolo_world_det_head.py:L370-L374`）

#### YOLO-World 的 V-L 融合路径（两层级）

**层级 1 — PAN（`yolo_world_pafpn.py:L106-L146`）**：
- PAN 中的 `MaxSigmoidAttnBlock` 在每个 top-down / bottom-up 层引入文本引导注意力
- `guide_fc: Linear(text_dim → embed_channels)` 将 text embed 投影为引导信号
- 注意力形式：`sigmoid(max_head_attention) * scale + bias`（`yolo_bricks.py:L88-L91`）

**层级 2 — Detection Head（`yolo_world_head.py:L69-L109`）**：
- `BNContrastiveHead`：图像特征 BN 后与 L2 归一化的文本特征做 einsum
- 公式：`(norm(BN(image_feat)) · norm(text_feat)) * exp(logit_scale) + bias`
- 这是 YOLO-World **唯一的文本-图像分类对齐方式**，所有开放词汇能力都源于此

### 4.3 词汇表管理

#### MAE-OVD

文本嵌入通过 `get_clip_text_encoder_fn`（`tools/train_pretrain.py:L105-L130`）在线计算：

```python
def get_clip_text_encoder_fn(clip_model_name):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(load_path, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(load_path, local_files_only=True)
    def encode(texts):
        inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        # ... device handling ...
        outputs = model.get_text_features(**inputs)
        return outputs  # (N, 512)
    return encode
```

每次训练时，类别名列表经 CLIP 编码为 512-dim 嵌入，再经 `TextEncoder` 投影到 256-dim，**在线计算，无缓存**。vocabulary 从 `scripts/prepare_obj365_class_texts.py` 生成的 JSON 文件读取类别文本。

#### YOLO-World

YOLO-World 支持多种文本嵌入来源（`mm_backbone.py:L59-L176`）：

```python
# 方式 1：HuggingCLIPLanguageBackbone - 在线计算
class HuggingCLIPLanguageBackbone:
    def forward(self, text):
        txt_outputs = self.model(**text)
        txt_feats = txt_outputs.text_embeds / txt_feats.norm(p=2, dim=-1, keepdim=True)
        return txt_feats

# 方式 2：PseudoLanguageBackbone - 离线缓存
class PseudoLanguageBackbone:
    def __init__(self, text_embed_path):
        self.text_embed = torch.load(text_embed_path, map_location='cpu')  # dict: {class_name: embed}
    def forward_text(self, text):
        text_embeds = torch.stack([self.text_embed[x.split("/")[0]] for x in text])
        return text_embeds.reshape(-1, num_per_batch[0], text_embeds.shape[-1])
```

`PseudoLanguageBackbone` 支持离线缓存文本嵌入（`forward_cache`），推理时直接读取，避免重复计算。训练时使用 `forward_text` 在线编码。

**词汇表构建**：JSON 文件（`data/texts/obj365v1_class_texts.json`）包含类别名到 CLIP 嵌入的映射。

### 4.4 去重 / NMS

#### MAE-OVD

MAE-OVD 的推理 `predict()` 方法（`yolo_world_det_head.py:L633-L713`）使用标准 `batched_nms`：

```python
keep = batched_nms(boxes, scores, labels, nms_iou)  # IoU threshold=0.7
```

**开放词汇场景下的类名相似性问题**：MAE-OVD 本身不包含基于 text-embedding 的去重。多个相似类名（如 "cat" 和 "dog"）各自产生独立的文本嵌入，分类头会对两者产生独立分数，NMS 基于 IoU 做框去重，但不处理语义重复。

#### YOLO-World

YOLO-World 的 `predict_by_feat()` 方法（`yolo_world_head.py:L600-L778`）同样使用 NMS：

```python
# yolox_style 时不做 max_per_img；否则使用 _bbox_post_process
results = self._bbox_post_process(results, cfg, rescale=False, with_nms=with_nms, img_meta=img_meta)
```

`_bbox_post_process` 即 YOLOv8Head 的 NMS 后处理。YOLO-World 同样**没有**基于 text-embedding 的去重机制。

**差异要点**：两者在开放词汇场景下的 NMS 策略一致——都是基于 IoU 的框级别去重，语义相似类名由 BNContrastiveHead 的 sigmoid 输出独立决定。MAE-OVD 的额外 IFSD 模块产生的 m_raw 可以被视为一种隐式的语义激活图，但它不参与最终的检测 NMS 流程。

---

## 五、输入与数据流差异

### 5.1 输入分辨率

| | MAE-OVD | YOLO-World |
|--|---------|------------|
| **训练分辨率** | 640×640（`train_image_size=(640,640)`，`bitl_ifsd_obj365.py:L159`） | 1280×1280（`img_scale=(1280,1280)`，`...1280ft.py:L21`） |
| **MAE 分支分辨率** | 224×224（`mae_vit_img_size=224`，`vit_mae.py` 的 ViT 输入） | 640×640（backbone 直接输入） |
| **推理分辨率** | 可变（由输入决定） | 1280×1280（`...1280ft.py`） |

### 5.2 训练数据流差异

#### MAE-OVD 预训练数据流

```
输入图像 → YOLO-World Backbone (frozen) → [F3, F4, F5]
                                   ↓
                    BiTL-PAN (jointly trained) ← Text Embedding (CLIP online, frozen)
                                   ↓
        IFSD: [F^y_3, F^y_4, F^y_5] + y → m_raw (B,1,20,20) → BCE Loss with GT mask
                                   ↓
                    YOLOWorldDetHead (jointly trained) → cls/reg/dist → dense ATSS → loss
                                   ↓ (并行)
                    ViT-MAE Encoder (frozen) → [F3, F4, F5] → MAE Decoder → MSE Loss
```

MAE-OVD 的预训练核心是 **IFSD 的 BCE loss**（`maeovd/losses/pretrain.py:L50-L82`）：`m_raw` 与 GT bbox 生成的 20×20 二值 mask 计算 BCE。GT mask 由 `bbox_to_mask()`（`pretrain.py:L9-L47`）生成，将 GT bbox 映射到 20×20 grid，bbox 覆盖的格点为 1，否则为 0。

同时可选激活 MAE 分支（`mae_lambda=0.1~0.2`，`mae_prob_branch=0.35`）：图像 resize 到 224×224 → ViT-MAE encoder → MAE decoder → 在 masked patches 上计算 MSE loss（`mae_lambda=0.1` 权重）。

**注意**：MAE-OVD 的 Box Head 在 `use_yolo_det_loss=True` 时同时计算 **dense detection loss**（`bitl_ifsd_obj365.py:L93`），这与 IFSD loss **并行**计算，共同优化 BiTL-PAN 和 Det Head。

#### YOLO-World 预训练数据流

```
输入图像 → MultiModalYOLOBackbone → Image: YOLOv8CSPDarknet → [P3,P4,P5]
                                  → Text: CLIP Language (frozen) → (num_classes, 512)
                           ↓
                    YOLOWorldPAFPN (mm_neck=True) ← Text Embedding
                           ↓
                    YOLOWorldHead → cls/logits + bbox + dist → ATSS/TAL → loss
                           ↓ (可选)
                    MAE Decoder (if mae_branch enabled) → MAE loss on masked patches
```

YOLO-World 的预训练核心是 **detection loss**（cls BCE + bbox GIoU + DFL），CLIP 文本嵌入仅作为分类对齐的目标，不生成额外的语义响应图。MAE decoder 是**可选辅助分支**（`prob=1.0`，即总是激活），mask ratio 0.75（`yolo_world/models/detectors/yolo_world.py:L42`）。

### 5.3 Loss 组成对比

| Loss 项 | MAE-OVD | YOLO-World |
|---------|---------|------------|
| **Cls loss** | BCE（`compute_loss_dense`，`yolo_world_det_head.py:L1219-L1226`） | BCE（`loss_cls`，`yolo_world_head.py:L550`） |
| **Reg loss** | GIoU（`yolo_world_det_head.py:L1228-L1231`） | GIoU / CIoU（`loss_bbox`，`yolo_world_head.py:L570-L572`） |
| **DFL loss** | CrossEntropy on DFL distribution（`yolo_world_det_head.py:L1265-L1276`） | CrossEntropy（`loss_dfl`，`yolo_world_head.py:L583-L588`） |
| **OVD 对齐 loss** | **IFSD BCE**：`m_raw` vs GT binary mask | **无**（CLS BCE 隐式对齐） |
| **MAE loss** | ViT-MAE MSE（可选，λ=0.1~0.2，p=0.35） | MAE MSE（可选，λ=0.1，p=1.0） |
| **辅助 loss** | `template_extractor_loss_weight=0.5`（`bitl_ifsd_obj365.py:L125`） | 无 |

---

## 六、训练策略 / 优化

### 6.1 训练配置对比

| 维度 | MAE-OVD | YOLO-World |
|------|---------|------------|
| **优化器** | AdamW（`optimizer_type="AdamW"`，`bitl_ifsd_obj365.py:L32`） | AdamW（`optim_wrapper: AdamW`，`...1280ft.py:L188-L201`） |
| **学习率** | 1e-4（`base_lr=1e-4`） | 2e-4（`base_lr=2e-4`，`...1280ft.py:L15`） |
| **Weight decay** | 0.05 | 0.025 |
| **Batch size** | 4/GPU（`train_batch_size_per_gpu=4`） | 4/GPU（`train_batch_size_per_gpu=4`） |
| **Epochs** | 30（`max_epochs=30`） | 20（`max_epochs=20`，`...1280ft.py:L9`） |
| **学习率调度** | CosineAnnealing（`lr_scheduler="cosine"`，`bitl_ifsd_obj365.py:L37`） | CosineAnnealing（`param_scheduler`，`...1280ft.py:L169`） |
| **Warmup** | 2 epochs（`warmup_epochs=2`） | 无明确 warmup 配置 |
| **Clip grad** | 10.0（`clip_grad_norm=10.0`） | 无特殊配置 |
| **EMA** | 无 | EMAHook（`momentum=0.0001`，`...1280ft.py:L172-L178`） |
| **Mosaic 禁用** | 最后 5 epochs（`disable_mosaic_epoch=5`，`bitl_ifsd_obj365.py:L164`） | 最后 2 epochs（`close_mosaic_epochs=2`，`...1280ft.py:L10`） |

### 6.2 预训练流程

#### MAE-OVD 预训练（Objects365）

```
Stage: Objects365 全量（约 174 万图）
Backbone: YOLO-World-v2-l（frozen）
可训练模块: BiTL-PAN + IFSD + Det Head + TextEncoder 投影层
辅助: ViT-MAE encoder（frozen）+ MAE decoder（可训练）
训练: 30 epochs，30k 样本/epoch，Mosaic（前 25 epochs）
Loss: IFSD BCE + Dense Detection (GIoU+DFL) + MAE MSE（可选）
```

#### YOLO-World 预训练（多阶段）

```
Stage 1: Objects365 v1 + GQA + Flickr30k 预训练（`yolo_world_v2_l_...pretrain.py`）
  - Backbone: YOLOv8CSPDarknet（从头训练）
  - Neck: YOLOWorldPAFPN（mm_neck=True）
  - Head: YOLOWorldHead（80 training classes）
  - CLIP: frozen
  - 训练: ~100 epochs（`max_epochs` 在 base config 中），1280×1280

Stage 2: Finetune（可选，COYO/LVIS 等）
  - Backbone: frozen
  - Neck + Head: jointly trained
  - CLIP: frozen
  - Loss: cls + bbox + dfl
```

### 6.3 推理时的 Prompt Tuning

#### MAE-OVD

MAE-OVD 在推理阶段**不进行 prompt tuning**。文本嵌入通过在线 CLIP 编码，类别名硬编码在 JSON 文件中。推理时直接调用 `predict()` 方法，文本嵌入经 `TextEncoder` 投影后送入 BiTL-PAN 和 Det Head。

#### YOLO-World

YOLO-World 在推理阶段支持 **reparameterization**（`yolo_world/models/detectors/yolo_world.py:L196-L199`）：

```python
def reparameterize(self, texts: List[List[str]]) -> None:
    self.texts = texts
    self.text_feats = self.backbone.forward_text(texts)
```

将文本嵌入**缓存**到 `self.text_feats`，后续推理直接使用缓存（`forward_text` 的 `forward_cache` 分支）。`num_test_classes` 可以不同于 `num_train_classes`，支持在任意词汇表上推理。

YOLO-World 还支持 **RepYOLOWorldHeadModule**（`yolo_world_head.py:L285-L340`）和 **RepVL-Part** 变体，其中 text embedding 通过可学习的 `self.embeddings` 参数化（`SimpleYOLOWorldDetector`，`detectors/yolo_world.py:L268-L293`），支持 **prompt tuning**：`embeddings.requires_grad=True` 时可以端到端微调文本嵌入。

---

## 七、总结对比表

| 模块 / 特性 | MAE-OVD | YOLO-World |
|-----------|---------|------------|
| **Backbone 类型** | CNN (YOLOv8CSPDarknet) + **独立 ViT-MAE encoder** | CNN (YOLOv8CSPDarknet) |
| **Backbone 输出通道** | (256, 512, 512) v2-l | (256, 512, 1024) v2-l（最终 P5） |
| **Backbone 预训练** | YOLO-World pretrain ckpt（冻结）+ ViT-MAE ImageNet | 多阶段 pretrain（Objects365+GQA+Flickr） |
| **Neck 类型** | **BiTL-PAN**（IR-IP + T-SSG，无标准 FPN） | **YOLOWorldPAFPN**（基于 YOLOv8PAFPN + MaxSigmoidAttnBlock） |
| **Neck 的 V-L 融合** | T-SSG 门控 + IR-IP 文本精炼 | MaxSigmoidAttnBlock 多头注意力 |
| **文本精炼模块** | **IR-IP**（GAP + 缩放点积注意力 → Y） | PAN 中每层 `guide_fc` 直接投影 |
| **检测头类型** | YOLO-World 解耦 head（复用） | YOLO-World 解耦 head |
| **分类-文本对齐** | `einsum('bchw,bkc->bkhw')` + BN + 可学温度 | 同 |
| **标签分配** | ATSS（`compute_loss_dense` 自实现） | ATSS / TAL（`third_party/mmyolo`） |
| **NMS** | `batched_nms` IoU=0.7 | `_bbox_post_process` |
| **文本编码器** | CLIP（在线，冻结）+ Linear 投影 | CLIP（在线/离线，冻结）+ 可选 Prompt Tuning |
| **文本嵌入维度** | CLIP 512 → 投影到 **256** | CLIP **512**（直接使用） |
| **OVD 核心机制** | **IFSD**：`m_raw` 文本对齐响应图 + BCE loss | **BNContrastiveHead**：cls-text 对比 |
| **MAE 辅助分支** | 独立 ViT-MAE encoder（224×224）+ MAE decoder，λ=0.1~0.2，p=0.35 | 作用于 backbone P5 的 MAE decoder，λ=0.1，p=1.0 |
| **预训练核心 loss** | **IFSD BCE**（m_raw vs GT mask）+ dense detection loss + MAE MSE | **Detection loss**（cls+reg+dfl）+ MAE MSE（可选） |
| **训练分辨率** | 640×640 | 1280×1280 |
| **优化器** | AdamW, lr=1e-4, wd=0.05, 30 epochs | AdamW, lr=2e-4, wd=0.025, 20 epochs |
| **EMA** | 无 | EMAHook momentum=0.0001 |
| **推理 Prompt Tuning** | 不支持 | 支持（`SimpleYOLOWorldDetector.embeddings` 可学习） |
| **开放词汇设计哲学** | **语义蒸馏导向**：通过 IFSD 将视觉-文本对齐显式建模为 20×20 热力图，配合 BCE loss 预训练；Box Head 基于此热力图做 dense detection | **对比学习导向**：通过 BNContrastiveHead 的矩阵乘法将视觉特征与文本嵌入做隐式对比对齐，分类 logits 直接来源于相似度 |

---

## 八、核心设计哲学差异

### MAE-OVD：语义蒸馏（Semantic Distillation）路线

MAE-OVD 的核心假设是：**预训练阶段需要一个中间语义表示层**来桥接视觉和文本。其 IFSD 模块生成 20×20 的 `m_raw` 热力图，明确地将"图像区域与文本语义的对齐程度"建模为一个可监督的响应图。这使得：

1. **预训练目标更丰富**：不仅有检测 loss（需要精确的 bbox），还有语义对齐 loss（只需粗略的 bbox 覆盖 grid）
2. **多模态信息融合更显式**：IR-IP 先精炼文本（用视觉特征），再引导视觉（用精炼后的文本）
3. **MAE 分支独立且互补**：ViT-MAE encoder 提供像素级自监督，IFSD 提供语义级跨模态监督，两者从不同角度增强表征

### YOLO-World：端到端对比（End-to-End Contrastive）路线

YOLO-World 的核心假设是：**检测头可以直接学习视觉特征与文本嵌入的对比关系**，不需要中间语义表示层。其 BNContrastiveHead 直接计算：

```
score(class_i) = sigmoid(BN(image_feat) · normalize(text_feat_i) * exp(logit_scale) + bias)
```

这意味着：
1. **更简洁的架构**：不需要 IFSD 那样的多层级融合，所有对齐在 head 中一次性完成
2. **更强的端到端特性**：文本嵌入直接指导特征学习，不需要中间的"伪标签"
3. **可扩展的 prompt tuning**：通过可学习的 text embeddings，可以快速适应新类别

### 本质差异

| | MAE-OVD | YOLO-World |
|--|---------|------------|
| **OVD 机制** | 显式语义蒸馏（IFSD 热力图 + BCE） | 隐式对比对齐（BNContrastiveHead + BCE） |
| **文本角色** | 文本精炼视觉（IR-IP），再由文本引导特征融合（T-SSG γ） | 文本通过 attention 直接调制每层 PAN 特征 |
| **预训练优势** | 语义对齐 loss 使模型对开放词汇更鲁棒 | 端到端优化更直接，训练效率高 |
| **推理复杂度** | 需多一步 BiTL-PAN + IFSD 计算 | 只需 PAN + Head，更简洁 |
| **适用场景** | 预训练阶段需要强语义对齐信号 | 实时推理 + 灵活 prompt tuning |