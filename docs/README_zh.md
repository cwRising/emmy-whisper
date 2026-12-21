# Emmy × Whisper（中文说明）

用 CloudRift 开源的 PyTorch→CUDA 编译器 [Emmy](https://github.com/cloudrift-ai/emmy) 编译 OpenAI 的 Whisper
语音识别模型，在 RTX 4090 / 5090 上验证正确性、对比速度。

**当前状态：** 测试框架已写好，尚未有 GPU 实测结果。仓库里的每个数字都会来自 `scripts/` 下的脚本，并附带运行环境信息。

## 为什么做这个

Emmy 的 recipe 和 golden 目前都是语言模型。在 Emmy 自己的 Voxtral Mini recipe 里，Emmy 只编译文本解码器，
Whisper 式的音频编码器仍由 vLLM 运行，Emmy 的 serving 也只支持文本。语音是空白。

Whisper 很适合：编码器输入固定为 30 秒音频，形状是静态的，正好符合 Emmy torch.compile 后端只支持静态形状的限制；
转写文字对不对一眼可见，还能用词错误率（WER）量化；从 tiny 到 large-v3 都能在单卡上完成。

## 分阶段

1. 编码器整体编译（`scripts/check_encoder.py`）
2. 逐层验证：卷积前端、编码器层、解码器层（`scripts/check_layers.py`）
3. 端到端转写：WER、与 eager 结果是否一致、实时率（`scripts/transcribe_eval.py`）
4. 解码器静态 KV 缓存（计划中，见 `docs/PLAN.md`）
5. 回馈上游：issue / PR、Whisper 的 recipe 或 golden、中英文技术报告

## 运行

```bash
pip install -r requirements.txt
bash run_all.sh
```

编译失败不会中断运行，会连同报错栈一起记录下来，每一条都可以整理成提给 Emmy 的 issue。
