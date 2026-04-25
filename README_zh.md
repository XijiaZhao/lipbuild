# 嘴唇学习 —— 单图片驱动流水线

完整复现论文《Learning Realistic Lip Motions for Humanoid Face Robots》
(Hu 等, Science Robotics 2026),整条流水线由 **一张正面人脸照片**
(`assets/531.jpg`)+ 离线 TTS + 预训练 Wav2Lip GAN 驱动。

---

## 1. 三个 Faceset(由 Xijia 定义)

整个项目围绕三个数据集 —— **FacesetA**、**FacesetB**、**FacesetC** —— 展开。
代码中只有这三类数据抽象,**理解每个 Faceset 的定义、用途和获取方式,
就掌握了项目的全部心智模型**。

### FacesetA —— 参考面孔

| 项 | 内容 |
|---|---|
| **定义** | 主体(机器人或人)的一张正面人脸照片 |
| **用途** | (a) 每次 Wav2Lip 生成合成帧时作为身份/姿态锚点;(b) 标准"中立姿态"图像 |
| **数量** | **1** 张(本项目:`assets/531.jpg`,282×293 RGB) |
| **仿真获取** | `src.wav2lip_data.load_reference_face` 加载,Haar 检测裁剪到面部,resize 到 96×96 BGR |
| **真实机器人** | 给机器人拍 **一张** 正面、光线良好、无遮挡的中立姿态照片,保存为 JPG/PNG。就这么简单 |

### FacesetB —— 合成语音目标帧

| 项 | 内容 |
|---|---|
| **定义** | Wav2Lip 在 (TTS 音频 + FacesetA) 输入下生成的嘴部动作帧库,扮演"机器人说话时应该长什么样"的角色 |
| **用途** | 教模型"说话是什么样子"的训练信号 —— 这些帧就是 FAT 要学着用电机指令复现的 **目标**。无指令 |
| **数量** | ≈ **500** 帧(由 `configs/config.yaml` 中的 `faceset_b_size` 控制) |
| **仿真获取** | `scripts/02_make_facesetB.py`:把 10 个英文句子经 pyttsx3 合成音频,再喂给 Wav2Lip(audio, FacesetA),把每帧 96×96 输出的下半部(嘴唇区)裁剪成 64×64 灰度图 |
| **真实机器人** | 与仿真完全相同。Wav2Lip 与身份无关 —— 给它(音频, 你机器人的脸)就能输出这台机器人的目标嘴型帧。无需硬件 |

### FacesetC —— 带电机指令标签的帧

| 项 | 内容 |
|---|---|
| **定义** | 主体在多种嘴型下的图像,**每帧附带一个 10 维归一化电机指令向量**,指明产生(或将产生)该嘴型的舵机状态。扮演论文中 motor babbling 库的角色 |
| **用途** | 训练 VAE(real 分支)、并在隐空间匹配时提供电机指令:每个 FacesetB 帧借用其最近邻 FacesetC 帧的指令 |
| **数量** | ≈ **1000** 帧 + 1000 个指令向量(由 `faceset_c_size` 控制) |
| **仿真获取** | `scripts/01_make_facesetC.py`:30 个句子(TTS 速率 120–190 WPM 变化以增加多样性)→ Wav2Lip(audio, FacesetA),然后从音频特征(能量、谱质心、低频比)**合成**每帧的 10 维指令。用合成指令向量代替真实舵机日志 |
| **真实机器人** | **这是唯一真正改变的步骤。** 把基于 Wav2Lip 的生成换成 **真实的 motor babbling**:<br>1. 采样一个安全的随机 10 维指令 `A ∈ [0,1]^10` <br>2. 发送到机器人 10 个舵机 <br>3. 等待稳定后用相机拍照 <br>4. 保存 `(image, A)` 对 <br>重复 1 000 ~ 20 000 次。论文使用 20 000 对 |

### 一目了然对比表

| | FacesetA | FacesetB | FacesetC |
|---|---|---|---|
| 数量 | 1 | ~500 | ~1000 |
| 是否带指令 | – | 否 | **是** (10 维) |
| 角色 | 身份 | 语音目标 | 指令库 |
| 仿真获取 | 拍 1 张照片 | Wav2Lip ⟵ TTS, A | Wav2Lip ⟵ TTS, A + 音频→指令启发式 |
| 真实机器人获取 | 拍 1 张照片 | **同左** (Wav2Lip 适用任何脸) | **motor babbling**:随机舵机指令 + 相机捕获 |

---

## 2. 项目流程

三个 Faceset 准备好后,剩下的就是论文的流水线。

```
                         ┌─────────────────┐
   FacesetA  ────────────┤   预训练         ├────── FacesetB (≈500)
   (1 张照片)             │   Wav2Lip GAN   ├────── FacesetC (≈1000) + 指令
                         └─────────────────┘
                                                       │
            ┌──────────────────────────────────────────┤
            ▼                                          ▼
      ┌──────────┐                              ┌──────────────┐
      │ Real-VAE │  在 FacesetC 上训练 ───►      │  Hybrid-VAE  │
      └──────────┘                              │  C ∪ B + 对齐损失
                                                └──────┬───────┘
                                                       │
                                       ┌───────────────┼───────────────┐
                                       ▼               ▼               ▼
                              编码 FacesetB     编码 FacesetC      共享隐空间
                                       │               │
                                       └─── 最近邻匹配 ───► 借用指令
                                                       │
                                                       ▼
                              对每个 B 帧:  (latent, 借用指令) 对
                                                       │
                                                       ▼
                                            ┌──────────────────┐
                                            │  Facial Action   │
                                            │   Transformer    │  过去指令 + 未来 latent
                                            │      (FAT)       │  → 预测指令
                                            └────────┬─────────┘
                                                     │
                                       部署 ─────────┴───────────────────────────────
                                       text → TTS → audio → Wav2Lip(audio, FacesetA)
                                       → VAE.encode → FAT → 每帧 10 维指令
                                       → 驱动 10 个舵机 (或检索 FacesetC 用于可视化)
```

### 阶段一览

| # | 脚本 | 做什么 | 产物 |
|---|---|---|---|
| 1 | `scripts/01_make_facesetC.py` | Wav2Lip(531.jpg, 30 句 TTS) → 1000 帧 + 音频派生 10 维指令 | `outputs/facesetC/` |
| 2 | `scripts/02_make_facesetB.py` | Wav2Lip(531.jpg, 10 句 TTS, 不重叠) → 500 目标帧 | `outputs/facesetB/` |
| 3 | `scripts/03_train_vae.py` | 在 C 上训练 Real-VAE,然后在 C∪B 上加对齐损失训练 Hybrid-VAE | `checkpoints/vae_*.pt`, `outputs/vae/` |
| 4 | `scripts/04_latent_match.py` | 每个 B 帧在隐空间找最近 C 帧,借用其指令 | `outputs/matching/` |
| 5 | `scripts/05_train_fat.py` | 编码-解码 Transformer 训练在 (latent, 指令) 序列上,带闭合损失 | `checkpoints/fat.pt`, `outputs/fat/` |
| 6 | `scripts/06_inference.py` | 新文本 → TTS → Wav2Lip → VAE → FAT → 指令序列 → 渲染 | `outputs/showcase/` |

---

## 3. 快速开始

```bash
cd lip_learning
pip install -r requirements.txt
# 系统依赖: libespeak-ng.so.1  (Ubuntu: sudo apt install espeak-ng)
bash run_all.sh
```

首次运行会从 Hugging Face 的 `Nekochu/Wav2Lip` 下载预训练 Wav2Lip
检查点(约 416 MB)并缓存到本地。

CPU 上总耗时约 8 分钟(Wav2Lip 是瓶颈 —— 两个 Faceset 的生成约占 5 分钟)。

---

## 4. 项目结构

```
lip_learning/
├── assets/531.jpg                # FacesetA(用户唯一需要提供的输入)
├── configs/config.yaml
├── src/
│   ├── wav2lip_data.py           # FacesetB + FacesetC 生成器
│   ├── wav2lip_real.py           # 预训练 Wav2Lip 包装
│   ├── real_tts.py               # 基于 pyttsx3 / espeak-ng 的离线 TTS
│   ├── vae.py
│   ├── matching.py
│   ├── fat.py
│   └── utils.py
├── scripts/                      # 01..06 阶段脚本
├── third_party/Wav2Lip/          # Rudrabha/Wav2Lip 克隆源
├── checkpoints/
├── outputs/
└── run_all.sh
```

---

## 5. 展示输出 (`outputs/showcase/<i>_<phrase>/`)

每个测试短语对应一个文件夹,包含:

| 文件 | 内容 |
|---|---|
| `audio.wav` | TTS 合成语音(可听懂) |
| `wav2lip_output.gif` | **96×96 彩色 Wav2Lip 原始输出** —— 合成的说话脸 |
| `wav2lip_frames.npz` | 所有 Wav2Lip 帧的 numpy 数组 |
| `synth_lip_strip.png` | 12 个采样的灰度嘴部裁剪(VAE 看到的内容) |
| `rendered_lip_strip.png` | FAT 预测出的指令检索到的 FacesetC 嘴部裁剪 |
| **`facesetC_retrieval.gif`** | **FAT 预测后的 FacesetC 全彩色检索动画**("机器人脸说话"视图) |
| **`facesetC_retrieval_strip.png`** | 20 帧检索 FacesetC 的对比图 |
| `comparison.gif` | 并排对照:合成目标 vs 检索结果(只看嘴部) |
| `commands.png` | 10 维电机指令轨迹图 |
| `report.json` | 隐空间 MSE + 帧数 |

---

## 6. 最新指标

| 阶段 | 指标 | 数值 |
|---|---|---|
| 1 | FacesetC 帧 / 指令数 | 1000 / 1000 |
| 2 | FacesetB 帧数 | 500 |
| 3 | Hybrid-VAE 验证 MSE (synth) | 0.00014 |
| 3 | 隐空间方差(活跃维) | 最高 1.46 |
| 4 | 平均隐空间最近邻距离 | 0.065 |
| 5 | FAT MAE / 闭合损失 | 0.140 / 0.003 |
| 6 | 平均隐空间 MSE(渲染 vs 合成) | 0.24 |
| 6 | 每条短语下检索到的 FacesetC 不重复帧数 | 最高 18/30 |

---

## 7. 参考资料

* 论文深度解读:`/home/xxz1277/facelip/Lip/Paper_Deep_Dive_Lip_Motion.md`
* 流水线摘要:`/home/xxz1277/facelip/Lip/Pipeline_Summary.md`
* Wav2Lip (Prajwal 等, 2020) —— 预训练音频→视频 GAN
* espeak-ng —— 通过 pyttsx3 调用的离线 TTS 后端
