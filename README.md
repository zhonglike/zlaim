# ZLAIM

[![No Claude](https://raw.githubusercontent.com/CyberJoy1995/no-claude/main/badge.svg)](https://github.com/CyberJoy1995/no-claude) [![No Claude](https://noclaude.spacepixel.cn/badge/s/3.svg)](https://noclaude.spacepixel.cn/s/3) · [拒绝 Anthropic 训练声明](https://github.com/CyberJoy1995/no-claude/blob/v0.1.0-preview.1/NO-CLAUDE.md)

小型多模态 AI 对话模型研发项目：小体积、低延迟、自然情绪化对话、理解幽默与中文网络梗、可配置人格，GGUF 本地推理部署。只做模型本身，不做聊天 App。

## 当前发布：ZLAIM-Chat 0.6B V1

- GGUF 下载（Q8_0 639MB / Q4_K_M 397MB）：https://huggingface.co/zhonglike/ZLAIM-Chat-0.6B-V1-GGUF
- safetensors 原版：https://huggingface.co/zhonglike/ZLAIM-Chat-0.6B-V1
- 发布页：https://zhonglike.tech/zlaim/

来源与能力边界（如实）：底座 Qwen/Qwen3-0.6B（Apache-2.0）SFT 微调，不是自研权重；数据约 4.36 万条逐源核许可（COIG/oasst2/smol-smoltalk/Tulu-3 过滤版/中文 R1 蒸馏集+自有种子），未用闭源输出蒸馏；只训 395 步（约 0.16 epoch），loss 1.84→1.53；网络梗选择题 50.5%，幽默易说教，偶有胡言，无检索。

本地运行（Windows）：

```powershell
Invoke-WebRequest https://github.com/ggml-org/llama.cpp/releases/download/b13304/llama-b13304-bin-win-vulkan-x64.zip -OutFile llama.zip
Expand-Archive llama.zip -DestinationPath llama -Force
cd llama
.\llama-cli.exe -m ..\zlaim-chat-0.6b-v1-Q8_0.gguf -ngl 99
```

## 路线图

- 0.8B 一体版（训练中）：意识理论全家桶+自我迭代+恋爱/陪伴数据；只报 Butlin 指标达成度，不宣称产生意识。
- 自研线：约 1B，JAX、GPU↔TPU 全状态续训；其后 Vision→Image 分阶段验收。
- 人格走配置参数，不单独训练。

## 内容

- `scripts/prepare_data.py` 数据准备 · `scripts/sft_kernel.py` SFT 训练 · `scripts/eval_chat.py` 评测
- `docs/CONSCIOUSNESS_ARCH.md` 意识架构设计摘要

## 许可

Apache-2.0。
