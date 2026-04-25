# 运行结果总结

从一张正面人脸照片(`assets/531.jpg`)出发,完整训练 VAE + FAT 并生成
最终语音展示。

---

## Faceset 数量与获取方式

| | 数量 | 来源 |
|---|---|---|
| FacesetA | 1 | `assets/531.jpg`(提供) |
| FacesetB | 500 | Wav2Lip(audio, FacesetA),10 句 TTS |
| FacesetC | 1000 | Wav2Lip(audio, FacesetA),30 句 TTS(语速变化)+ 音频派生的 10 维指令 |

---

## 阶段指标

| 阶段 | 指标 | 数值 |
|---|---|---|
| 3 | Real-VAE 验证 MSE | 0.00021 |
| 3 | Hybrid-VAE 验证 MSE (synth) | 0.00014 |
| 3 | 隐空间活跃维方差 | 最高 1.46(未坍缩) |
| 4 | 平均隐空间最近邻距离 | 0.065(4 轮平稳) |
| 5 | FAT 最终 MAE | 0.140 |
| 5 | FAT 闭合损失 | 0.003 |
| 6 | 平均隐空间 MSE(渲染 vs 合成) | 0.24 |
| 6 | 每条短语下检索到的 FacesetC 不重复帧数 | 最高 18/30 |

---

## 每条短语的展示

`outputs/showcase/` 下的三条测试短语:

| 文件夹 | 短语 | 帧数 | latent_mse |
|---|---|---|---|
| 00_hello_world | "hello world" | 30 | 0.26 |
| 01_my_name_is_a_robot | "my name is a robot" | 30 | 0.22 |
| 02_a_quick_brown_fox_jumps | "a quick brown fox jumps" | 30 | 0.25 |

每个文件夹包含:
* `audio.wav` —— pyttsx3 合成语音
* `wav2lip_output.gif` + `wav2lip_frames.npz` —— Wav2Lip 原始 96×96 输出
* `synth_lip_strip.png` —— VAE 输入
* `rendered_lip_strip.png` —— 灰度嘴部检索结果
* **`facesetC_retrieval.gif`** —— FAT 输出对应的 FacesetC 帧(全彩色)
* **`facesetC_retrieval_strip.png`** —— 20 帧检索条
* `comparison.gif` —— 合成 vs 检索 并排
* `commands.png` —— 10 维轨迹
* `report.json`

---

## 核心结论

只需提供一张照片,其他全部 —— 音频、目标嘴型帧、带电机指令的帧、
训练好的 VAE/FAT、最终说话脸动画 —— 都由代码自动生成。

如要部署到真机,**只需把 Phase 1(FacesetC)替换为真实 motor babbling**;
其余 5 个阶段不变。
