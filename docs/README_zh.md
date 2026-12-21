<img alt="Emmy × Whisper" src="../assets/logo.svg" width="96">

# Emmy × Whisper（中文说明）

**让语音识别通过开源 ML 编译器运行，并在它声称支持的每一种语言上验证结果。**

本项目用 CloudRift 开源的 PyTorch→CUDA 编译器 [Emmy](https://github.com/cloudrift-ai/emmy) 编译 OpenAI 的 Whisper
语音识别模型，在 RTX 4090 / 5090 上验证正确性、对比速度，而且覆盖几十种语言，而不只是英语。同时用 CUDA 内核把
Whisper 的音频预处理搬上 GPU，让从波形到文字的整条链路都在显卡上运行。

> **当前状态：** C/C++ 前端已在 CPU 上构建并通过测试；CUDA 内核的代码逻辑在 CI 中于 CPU 上与 C++ 参考实现比对。
> **尚无任何 GPU 实测结果。** 仓库报告的每个数字都会来自 `scripts/` 下的脚本，并附带运行环境信息。

## 为什么重要

语音识别是无障碍基础设施：它把课堂、电话、会议和视频转成文字，服务听不到声音的人。
[世界卫生组织](https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss)估计，全球超过 5% 的人口、
约 4.3 亿人需要针对致残性听力损失的康复服务，其中近 80% 生活在中低收入国家。

开源语音识别能否真正惠及这些人，取决于两点：

1. **运行成本。** 只有推理足够便宜，学校、诊所和小型公益组织才用得起实时字幕。编译器能让同一个模型在同一张卡上跑得更快。
2. **能否用他们的语言工作。** 编译优化通常只在英语上验证。低资源语言的错误率本来就高，一个小到不影响英语 WER
   的数值变化，可能就会让斯瓦希里语、约鲁巴语或高棉语的识别出错。默认没有人检查这一点。

## 为什么选 Emmy 和 Whisper

Emmy 的 recipe 和 golden 目前都是语言模型。在 Emmy 自己的 Voxtral Mini recipe 里，Emmy 只编译文本解码器，
Whisper 式的音频编码器仍由 vLLM 运行，Emmy 的 serving 也只支持文本，语音是空白。Whisper 的编码器输入固定为
30 秒音频，形状天然静态，正好符合 Emmy 只编译静态形状的设计。

## 代码组成

| 部分 | 语言 | 作用 |
|---|---|---|
| `csrc/wav_reader.c` | C | WAV 读取：PCM 16/24/32 位与 float32、多声道混成单声道、重采样 |
| `csrc/logmel.cpp` | C++ | CPU 参考实现，与 OpenAI Whisper 的预处理一致 |
| `csrc/logmel_kernel.cu` | CUDA | GPU 版 log-mel，每个线程块处理一帧 |
| `csrc/logmel_ext.cpp` | C++ | PyTorch 扩展绑定 |
| `scripts/*.py` | Python | 各阶段评测：前端、编码器、逐层、端到端、多语言 |

## 已验证的结果（CPU，CI 每次推送自动复现）

- C++ mel 滤波器与 librosa 一致（相对误差 1e-4 以内）
- C++ log-mel 与独立的 NumPy/librosa 参考实现相比，最大误差 < 2e-4
- CUDA 内核代码在 CPU 上模拟运行，与 C++ 参考实现相比，最大误差 4.4e-5

## 分阶段

0. GPU 前端验证与测速（`check_frontend.py`）
1. 编码器整体编译（`check_encoder.py`）
2. 逐层验证（`check_layers.py`）
3. 端到端转写（`transcribe_eval.py`），以及 FLEURS 多语言逐个评测（`fleurs_eval.py`）
4. 解码器静态 KV 缓存（计划中）
5. 回馈上游：issue / PR、Whisper 的 recipe 或 golden、中英文技术报告

## 算力

每个配置都是“模型尺寸 × 精度 × 后端 × GPU”的矩阵，多语言评测再乘以语言数和语句数。
详细估算见 [PLAN.md](PLAN.md)，合计约 710 GPU 小时（RTX 4090 与 RTX 5090）。

## 运行

```bash
make all && make test && make emulate      # 仅 CPU：构建并测试 C/C++ 前端
pip install -r requirements.txt
pip install -e . --no-build-isolation      # 有 GPU 时：构建 CUDA 前端
bash run_all.sh
```
