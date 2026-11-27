# Tessera-PAN 极详细流程图集

本文件用“系统边界 → Neck 主图 → 子模块微图 → 初始化与加载”的层级表达完整计算流程。这样既保留每一步算子细节，也避免把所有内容挤进一张无法阅读的巨图。

## 图例与固定配置

| 记号 | 含义 |
|---|---|
| 实线箭头 | 图像/文本张量的数据流 |
| 虚线箭头 | guide、参数控制或旁路条件 |
| `P3/P4/P5` | backbone 输出，stride 8/16/32 |
| `T3/T4/T5` | top-down 后的三尺度特征 |
| `O3/O4/O5` | neck 输出到检测头的特征 |
| `txt` | backbone 原始文本 `[B,L,512]` |
| `txt+` | TIA 产生、仅在 neck 内使用的增强文本 |

已解析配置：`C=[256,512,512]`，`D=512`，`K=8`，TIA `E=256`，VLG 文本 heads=4，TIA 文本 heads=8。

## 1. 端到端系统边界

```mermaid
flowchart LR
    IMG["输入图像<br/>B×3×H×W"] --> PRE["YOLOWDetDataPreprocessor<br/>BGR→RGB；除以 255；padding/batch"]
    LABEL["文本列表<br/>B×L 个类别/提示"] --> TOKEN["CLIP tokenizer + text encoder"]

    PRE --> VBACK["YOLOv8-l image backbone"]
    TOKEN --> TXT["原始 txt_feats<br/>B×L×512"]
    VBACK --> P3["P3<br/>B×256×H/8×W/8"]
    VBACK --> P4["P4<br/>B×512×H/16×W/16"]
    VBACK --> P5["P5<br/>B×512×H/32×W/32"]

    P3 --> NECK["TesseraPAN<br/>CMB → top-down VLG → TIA → bottom-up VLG"]
    P4 --> NECK
    P5 --> NECK
    TXT --> NECK

    NECK --> O3["O3<br/>B×256×H/8×W/8"]
    NECK --> O4["O4<br/>B×512×H/16×W/16"]
    NECK --> O5["O5<br/>B×512×H/32×W/32"]

    O3 --> HEAD["YOLOWorldHead<br/>回归分支 + 视觉文本对比分支"]
    O4 --> HEAD
    O5 --> HEAD
    TXT -->|"注意：仍是原始文本，不是 TIA 文本"| HEAD
    HEAD --> RAW["三尺度分类 logits<br/>bbox distribution / DFL"]
    RAW --> POST["decode → score filter → NMS"]
    POST --> DET["最终 boxes / labels / scores"]
```

关键边界：TesseraPAN 只返回图像特征。下图中的 `txt+` 不会从 neck 返回给 head。

## 2. 原版 v2-l 与 Tessera-PAN 主路径并列

```mermaid
flowchart TB
    subgraph BASE["原版 YOLOWorldPAFPN"]
        BP["P3,P4,P5"] --> BR["reduce_layers<br/>3×Identity"]
        BT["原始 txt"] -.-> BTD["top_down_layers<br/>2×MaxSigmoid-CSP"]
        BR --> BTD
        BTD --> BI["inner_outs=[T3,T4,T5]"]
        BI --> BBU["bottom_up_layers<br/>2×MaxSigmoid-CSP"]
        BT -.-> BBU
        BBU --> BO["out_layers<br/>3×Identity"]
        BO --> BOUT["O3,O4,O5"]
    end

    subgraph TESS["TesseraPAN"]
        TP["P3,P4,P5"] --> TE["embedding_layers<br/>3×Identity"]
        TT["原始 txt"] -.-> TC["CMB_0 串行 CMB_1"]
        TE --> TC
        TC --> TTD["fuse_td_blocks<br/>2×VLGCSP"]
        TT -.-> TTD
        TTD --> TI["inner_outs=[T3,T4,T5]"]
        TI --> TIA["TIA<br/>5²+3²+2²=38 visual tokens"]
        TT --> TIA
        TIA --> TPX["增强 txt+"]
        TI --> TBU["fuse_bu_blocks<br/>2×VLGCSP"]
        TPX -.-> TBU
        TBU --> TH["head_ready_proj<br/>3×Identity"]
        TH --> TOUT["O3,O4,O5"]
    end
```

两者保留相同的 top-down/bottom-up 尺度骨架；新增节点和 guide 改线使完整计算图不同。

## 3. TesseraPAN 三尺度主流程：逐张量、逐操作

```mermaid
flowchart TB
    TXT["txt 原始文本<br/>B×L×512"]
    P3["P3<br/>B×256×H/8×W/8"] --> E3["embedding[0]<br/>Identity"]
    P4["P4<br/>B×512×H/16×W/16"] --> E4["embedding[1]<br/>Identity"]
    P5["P5<br/>B×512×H/32×W/32"] --> E5["embedding[2]<br/>Identity"]

    E3 --> C01["CMB_0<br/>对齐到 H/16<br/>(256,512) 双向消息"]
    E4 --> C01
    TXT -.-> C01
    C01 --> R3A["R3a<br/>B×256×H/8×W/8"]
    C01 --> R4A["R4a<br/>B×512×H/16×W/16"]

    R4A --> C12["CMB_1<br/>对齐到 H/32<br/>(512,512) 双向消息"]
    E5 --> C12
    TXT -.-> C12
    C12 --> R4B["R4b<br/>B×512×H/16×W/16"]
    C12 --> T5["T5=R5a<br/>B×512×H/32×W/32"]

    T5 --> UP5["nearest ×2"]
    UP5 --> U5["U5<br/>B×512×H/16×W/16"]
    U5 --> CAT4["cat dim=1<br/>上采样在前"]
    R4B --> CAT4
    CAT4 --> C4["C4<br/>B×1024×H/16×W/16"]
    C4 --> TD0["fuse_td[0] VLGCSP<br/>Cin=1024,O=512,M=256"]
    TXT -.-> TD0
    TD0 --> T4["T4<br/>B×512×H/16×W/16"]

    T4 --> UP4["nearest ×2"]
    UP4 --> U4["U4<br/>B×512×H/8×W/8"]
    U4 --> CAT3["cat dim=1<br/>上采样在前"]
    R3A --> CAT3
    CAT3 --> C3["C3<br/>B×768×H/8×W/8"]
    C3 --> TD1["fuse_td[1] VLGCSP<br/>Cin=768,O=256,M=128"]
    TXT -.-> TD1
    TD1 --> T3["T3<br/>B×256×H/8×W/8"]

    T3 --> TIA["TIA<br/>视觉投影/池化 → 文本 self-attn → cross affinity"]
    T4 --> TIA
    T5 --> TIA
    TXT --> TIA
    TIA --> TXTP["txt+<br/>B×L×512<br/>仅 neck 内部"]

    T3 --> O3["O3=T3"]
    O3 --> DOWN3["down_proj[0]<br/>Conv 3×3 s2 p1<br/>256→256 + BN + SiLU"]
    DOWN3 --> D3["D3<br/>B×256×H/16×W/16"]
    D3 --> BCAT4["cat dim=1"]
    T4 --> BCAT4
    BCAT4 --> B4["B4<br/>B×768×H/16×W/16"]
    B4 --> BU0["fuse_bu[0] VLGCSP<br/>Cin=768,O=512,M=256"]
    TXTP -.-> BU0
    BU0 --> O4["O4<br/>B×512×H/16×W/16"]

    O4 --> DOWN4["down_proj[1]<br/>Conv 3×3 s2 p1<br/>512→512 + BN + SiLU"]
    DOWN4 --> D4["D4<br/>B×512×H/32×W/32"]
    D4 --> BCAT5["cat dim=1"]
    T5 --> BCAT5
    BCAT5 --> B5["B5<br/>B×1024×H/32×W/32"]
    B5 --> BU1["fuse_bu[1] VLGCSP<br/>Cin=1024,O=512,M=256"]
    TXTP -.-> BU1
    BU1 --> O5["O5<br/>B×512×H/32×W/32"]

    O3 --> H3["head_ready_proj[0]<br/>Identity"]
    O4 --> H4["head_ready_proj[1]<br/>Identity"]
    O5 --> H5["head_ready_proj[2]<br/>Identity"]
    H3 --> RET["return tuple(O3,O4,O5)"]
    H4 --> RET
    H5 --> RET
```

1280×1280 输入时，把图中的 `H/8,H/16,H/32` 分别替换为 160、80、40。

## 4. CMB 微流程：一次相邻尺度双向交换

```mermaid
flowchart TB
    A["feat_a<br/>B×c_a×Ha×Wa"] --> ALIGN_A["若需要：bilinear 到 target_hw<br/>align_corners=False"]
    B["feat_b<br/>B×c_b×Hb×Wb"] --> ALIGN_B["若需要：bilinear 到 target_hw<br/>align_corners=False"]
    TARGET["target_hw=<br/>逐维 min(Ha,Hb), min(Wa,Wb)"] -.-> ALIGN_A
    TARGET -.-> ALIGN_B

    TXT["text<br/>B×L×512"] --> MEAN["mean over L<br/>B×512"]
    MEAN --> GL["gate_low Linear<br/>512→mid_a<br/>W=0,b=0"]
    MEAN --> GH["gate_high Linear<br/>512→mid_b<br/>W=0,b=0"]
    GL --> SGL["sigmoid → g_a=0.5 at init"]
    GH --> SGH["sigmoid → g_b=0.5 at init"]

    ALIGN_A --> LTM["low_to_mid<br/>1×1, c_a→mid_a, no bias"]
    ALIGN_B --> HTL["high_to_low<br/>1×1, c_b→mid_a, no bias"]
    LTM --> MULA["a_mid × g_a"]
    SGL --> MULA
    MULA --> CATA["cat channel<br/>2×mid_a"]
    HTL --> CATA
    CATA --> FL["fuse_low<br/>1×1, 2mid_a→c_a"]
    FL --> RESTA["bilinear 恢复 Ha×Wa（若需要）"]
    RESTA --> SCALEA["scale[0] × delta_a<br/>scale[0]=0 at init"]
    A --> ADDA["residual add"]
    SCALEA --> ADDA
    ADDA --> OA["out_a<br/>同 feat_a 形状"]

    ALIGN_B --> HTM["high_to_mid<br/>1×1, c_b→mid_b, no bias"]
    ALIGN_A --> LTH["low_to_high<br/>1×1, c_a→mid_b, no bias"]
    HTM --> MULB["b_mid × g_b"]
    SGH --> MULB
    MULB --> CATB["cat channel<br/>2×mid_b"]
    LTH --> CATB
    CATB --> FH["fuse_high<br/>1×1, 2mid_b→c_b"]
    FH --> RESTB["bilinear 恢复 Hb×Wb（若需要）"]
    RESTB --> SCALEB["scale[1] × delta_b<br/>scale[1]=0 at init"]
    B --> ADDB["residual add"]
    SCALEB --> ADDB
    ADDB --> OB["out_b<br/>同 feat_b 形状"]
```

当前两个实例：

```text
CMB_0: c_a=256, c_b=512, mid_a=64,  mid_b=128, 参数=409,794
CMB_1: c_a=512, c_b=512, mid_a=128, mid_b=128, 参数=655,618
```

## 5. VLG-CSP 默认模式微流程

```mermaid
flowchart TB
    X["x<br/>B×Cin×Hs×Ws"] --> MAIN["main_conv<br/>1×1 Conv-BN-SiLU<br/>Cin→2M"]
    MAIN --> SPLIT["split channel<br/>M + M"]
    SPLIT --> S0["s0 bypass<br/>B×M×Hs×Ws"]
    SPLIT --> S1["s1<br/>B×M×Hs×Ws"]
    S1 --> DB1["DarknetBottleneck 1<br/>3×3 Conv-BN-SiLU ×2<br/>no identity"]
    DB1 --> B1["b1"]
    B1 --> DB2["DarknetBottleneck 2<br/>3×3 Conv-BN-SiLU ×2"]
    DB2 --> B2["b2"]
    B2 --> DB3["DarknetBottleneck 3<br/>3×3 Conv-BN-SiLU ×2"]
    DB3 --> B3["b3"]

    B3 --> MAXS["继承 MaxSigmoidAttnBlock"]
    GUIDE["guide<br/>B×L×512"] -.-> MAXS
    MAXS --> ABASE["attn_base<br/>B×M×Hs×Ws"]

    B3 --> TOA["ToA-SAG residual<br/>K=8"]
    GUIDE -.-> TOA
    TOA --> RTOA["scale_toa × anchor modulation<br/>初始为 0"]
    ABASE --> ADDATT["add"]
    RTOA --> ADDATT
    ADDATT --> ATT["combined attention slice"]

    GUIDE --> TIN["txt_in Linear<br/>512→M, no bias"]
    TIN --> TR["TransformerEncoderLayer ×1<br/>heads=4, FFN=2M, GELU, dropout=0"]
    TR --> TMAX["max over L<br/>B×M"]
    TMAX --> OPROJ["out_proj Linear<br/>M→M, no bias<br/>weight=0 at init"]
    OPROJ --> UNSQ["unsqueeze → B×M×1×1"]
    UNSQ --> BOUND["1 + 0.1×tanh(delta)<br/>初始=1；范围 0.9..1.1"]
    ATT --> MULATT["multiply attention slice"]
    BOUND --> MULATT

    S0 --> CAT["cat channel<br/>[s0,s1,b1,b2,b3,gated_attn]<br/>共 6M"]
    S1 --> CAT
    B1 --> CAT
    B2 --> CAT
    B3 --> CAT
    MULATT --> CAT
    CAT --> FINAL["final_conv<br/>1×1 Conv-BN-SiLU<br/>6M→O"]
    FINAL --> Y["y<br/>B×O×Hs×Ws"]
```

默认 `attention_gated` 只门控 attention slice。历史复现实验模式：`gated` 在 `final_conv` 后门控整个 y；`additive` 在 y 上直接加文本 delta。

## 6. 原版 MaxSigmoidAttnBlock 微流程

```mermaid
flowchart LR
    V["visual b3<br/>B×M×Hs×Ws"] --> EV["embed_conv<br/>当前 E=M → Identity"]
    EV --> RV["reshape<br/>B×h×d×Hs×Ws<br/>d=E/h=32"]

    G["guide<br/>B×L×512"] --> GFC["guide_fc Linear<br/>512→E"]
    GFC --> RG["reshape<br/>B×L×h×d"]

    RV --> DOT["每像素/每 head<br/>与所有 L token 点积"]
    RG --> DOT
    DOT --> SIM["similarity<br/>B×h×Hs×Ws×L"]
    SIM --> MAXL["max over L"]
    MAXL --> SCALE["÷sqrt(d) + learned bias[h]"]
    SCALE --> SIG["sigmoid<br/>B×h×Hs×Ws"]

    V --> PCONV["project_conv<br/>3×3 Conv-BN<br/>M→M"]
    PCONV --> RP["reshape<br/>B×h×M/h×Hs×Ws"]
    RP --> MUL["逐 head 乘 attention weight"]
    SIG --> MUL
    MUL --> OUT["reshape<br/>B×M×Hs×Ws"]
```

注意 `max over L`：这是“最匹配文本”门，不是对文本 token 做 softmax 求和。

## 7. ToA-SAG 微流程

```mermaid
flowchart TB
    TXT["guide<br/>B×L×D，D=512"] --> AVG["mean over L"]
    AVG --> TBAR["global text summary<br/>B×D"]
    TBAR --> AP["anchor_proj<br/>Linear D→K×M<br/>无 bias；std=0.02"]
    AP --> AR["reshape anchors<br/>B×K×M，K=8"]

    VIS["b3 visual<br/>B×M×Hs×Ws"] --> VA["visual_to_anchor<br/>1×1 Conv M→K + bias"]
    VA --> SM["softmax over K"]
    SM --> AFF["affinity<br/>B×K×Hs×Ws"]
    AFF --> FLAT["flatten spatial<br/>B×K×HsWs"]

    AR --> BMM["BMM: anchors transpose × affinity"]
    FLAT --> BMM
    BMM --> MOD["modulation<br/>B×M×HsWs"]
    MOD --> RESHAPE["reshape<br/>B×M×Hs×Ws"]
    RESHAPE --> S["multiply learned scale<br/>scale=0 at init"]
    S --> RES["ToA residual correction"]
```

该模块返回 correction；VLG-CSP 把它加到 `attn_base`。独立调用 `ToASAG.forward` 时才执行 `x + correction`。

## 8. TIA 微流程：38 个视觉 token 到增强文本

```mermaid
flowchart TB
    T3["T3<br/>B×256×H/8×W/8"] --> P3["proj[0]<br/>1×1 Conv+bias<br/>256→256；无 BN/act"]
    T4["T4<br/>B×512×H/16×W/16"] --> P4["proj[1]<br/>1×1 Conv+bias<br/>512→256；无 BN/act"]
    T5["T5<br/>B×512×H/32×W/32"] --> P5["proj[2]<br/>1×1 Conv+bias<br/>512→256；无 BN/act"]
    P3 --> POOL3["AdaptiveMaxPool 5×5"]
    P4 --> POOL4["AdaptiveMaxPool 3×3"]
    P5 --> POOL5["AdaptiveMaxPool 2×2"]
    POOL3 --> TOK3["flatten+transpose<br/>B×25×256"]
    POOL4 --> TOK4["B×9×256"]
    POOL5 --> TOK5["B×4×256"]
    TOK3 --> VCAT["concat token dim"]
    TOK4 --> VCAT
    TOK5 --> VCAT
    VCAT --> VT["v_tokens<br/>B×38×256"]

    TXT["text<br/>B×L×512"] --> TQ["txt_q Linear<br/>512→256"]
    TXT --> TV["txt_in Linear<br/>512→256"]
    TQ --> QK["q_txt = k_txt<br/>B×L×256"]
    QK --> MHA["nn.MultiheadAttention<br/>8 heads；dropout=0"]
    TV --> MHA
    MHA --> TE["txt_enhanced<br/>B×L×256"]

    VT --> AK["affinity_k Linear<br/>256→256"]
    VT --> AV["affinity_v Linear<br/>256→256"]
    AK --> KVIS["k_v<br/>B×38×256"]
    AV --> VVIS["v_v<br/>B×38×256"]
    TE --> SDPA["scaled_dot_product_attention<br/>unsqueeze head axis<br/>实际 1 个逻辑 cross head"]
    KVIS --> SDPA
    VVIS --> SDPA
    SDPA --> VMSG["v_msg<br/>B×L×256"]
    VMSG --> OUTP["out Linear<br/>256→512<br/>weight std=1e-3,bias=0"]
    OUTP --> DELTA["delta<br/>B×L×512"]
    DELTA --> SCALE["multiply learned scale<br/>scale=0 at init"]
    TXT --> ADD["residual add"]
    SCALE --> ADD
    ADD --> ENH["enhanced_txt<br/>B×L×512<br/>只送 bottom-up"]
```

`tia_num_heads=8` 不控制 cross affinity 的 head 数；它只控制上图的文本 MHA。

## 9. 初始化时的前向恒等与梯度开启

```mermaid
flowchart LR
    LOSS["loss gradient"] --> B1["边界参数第 1 步获得梯度"]

    subgraph INIT["初始化时对外贡献为 0"]
        I1["ToA scale=0"]
        I2["CMB scale=[0,0]"]
        I3["VLG out_proj=0<br/>multiplier=1"]
        I4["TIA scale=0"]
    end

    I1 --> EQ["共享路径输出与原版等价"]
    I2 --> EQ
    I3 --> EQ
    I4 --> EQ

    B1 --> S1["ToA scale 更新"]
    B1 --> S2["CMB scales 更新"]
    B1 --> S3["VLG out_proj 更新"]
    B1 --> S4["TIA scale 更新"]

    S1 --> N1["后续 step：anchor_proj / visual_to_anchor 获得梯度"]
    S2 --> N2["后续 step：CMB conv / gates 获得梯度"]
    S3 --> N3["后续 step：txt_in / Transformer 获得梯度"]
    S4 --> N4["后续 step：TIA 内部投影与 attention 获得梯度"]
```

“初始等价”要求共享权重已正确载入且上述边界仍为初始化值；训练后 checkpoint 不满足这一前提。

## 10. 原版 checkpoint 到 Tessera 的加载流程

```mermaid
flowchart TB
    CKPT["原版 detector state_dict<br/>键含 neck.*"] --> CALL["model.load_state_dict"]
    CALL --> PRE["TesseraPAN pre-hook<br/>只重写 neck 下第一层根名"]
    PRE --> MAP1["reduce_layers → embedding_layers"]
    PRE --> MAP2["upsample_layers → up_interp"]
    PRE --> MAP3["downsample_layers → down_proj"]
    PRE --> MAP4["top_down_layers → fuse_td_blocks"]
    PRE --> MAP5["bottom_up_layers → fuse_bu_blocks"]
    PRE --> MAP6["out_layers → head_ready_proj"]
    PRE --> MAP7["text_enhancer → tessera_text_anchor<br/>v2-l baseline 实际无此根"]

    MAP3 --> SHARED["载入共享 Conv/BN 参数"]
    MAP4 --> SHARED2["依靠继承保留内部名<br/>main_conv / blocks / final_conv / attn_block"]
    MAP5 --> SHARED2

    NEW["新键在原版中不存在<br/>toa_sag / txt_in / txt_blocks / out_proj<br/>cmb_reduce / TIA"] --> MISS["strict=True: missing keys<br/>strict=False: 保留新模块初始化"]
    SHARED --> RESULT["共享路径恢复原版权重"]
    SHARED2 --> RESULT
    MISS --> RESULT

    COLLIDE["旧根键与新根键同时存在"] --> ERROR["歧义检查 → RuntimeError"]
```

因此兼容性应理解为“共享路径自动改名复用”，不是“所有 Tessera 参数都能从原版严格恢复”。

## 11. 参数流与训练冻结关系

```mermaid
flowchart TB
    PARAM["model.named_parameters"] --> MATCH["YOLOWv5OptimizerConstructor<br/>custom key 按字符串长度降序匹配"]
    MATCH --> OLD["继承 neck 路径<br/>只匹配 neck"]
    MATCH --> CMB["名字含 cmb_reduce"]
    MATCH --> TOA["名字含 toa_sag"]
    MATCH --> TIA["名字含 tessera_text_anchor"]
    MATCH --> VLG["完整名字匹配<br/>fuse_*.*.txt_in / txt_blocks / out_proj"]

    OLD --> LR0["lr_mult=0<br/>共享路径冻结"]
    CMB --> LR1["lr_mult=0.01"]
    TOA --> LR1
    TIA --> LR1
    VLG --> LR1
    LR1 --> ABS["base lr 1e-4 → 分组 lr 1e-6<br/>再受 LinearLR 前 1000 iter 影响"]

    BN["所有 BatchNorm"] --> HOOK["FreezeBatchNormStatsHook<br/>每 iter 设 eval"]
    HOOK --> BUF["running_mean / running_var / counter 不变"]

    LR1 --> AUDIT["TesseraTrainabilityHook"]
    AUDIT --> REPORT["审计：参数是否改变<br/>是否见过非零有限梯度"]
```

## 12. 一次 1280×1280 前向的尺寸检查表

| 节点 | 张量形状 |
|---|---|
| P3 / R3a | `[B,256,160,160]` |
| P4 / R4a / R4b | `[B,512,80,80]` |
| P5 / T5 | `[B,512,40,40]` |
| P5 upsample | `[B,512,80,80]` |
| top-down P4 concat | `[B,1024,80,80]` |
| T4 | `[B,512,80,80]` |
| T4 upsample | `[B,512,160,160]` |
| top-down P3 concat | `[B,768,160,160]` |
| T3 / O3 | `[B,256,160,160]` |
| down O3 | `[B,256,80,80]` |
| bottom-up P4 concat | `[B,768,80,80]` |
| O4 | `[B,512,80,80]` |
| down O4 | `[B,512,40,40]` |
| bottom-up P5 concat | `[B,1024,40,40]` |
| O5 | `[B,512,40,40]` |
| TIA visual tokens | `[B,38,256]` |
| 原始/增强文本 | `[B,L,512]` |

审计日期：2026-09-26。
