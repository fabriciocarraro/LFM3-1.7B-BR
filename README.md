# LFM3-1.7B-BR

A Brazilian Portuguese post-training of [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) for agents with tools, tasks over provided context and instruction following, in thinking and non-thinking modes, without losing what the base model already did well (English, JSON and tool calls).

**[Model on Hugging Face](https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR)** · **[Tutorial (EN)](https://fabriciocarraro.com.br/posts/how-to-fine-tune-an-llm-for-brazilian-portuguese/)** · [Tutorial (PT)](https://fabriciocarraro.com.br/posts/como-fine-tunar-um-llm-pro-portugues-do-brasil/) · [GGUF](https://huggingface.co/bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF)

> An independent community project by Fabrício Carraro. It is not an official Liquid AI release.

<p align="center"><img src="https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR/resolve/main/assets/highlights.png" alt="Bar chart: LFM3-1.7B-BR against the base model, Gemma 4 E2B, MiniCPM5-2B and Qwen3.5-2B on ENEM 2026, Lumen PT, Structured Output, CAPITU conversations, BRoverbs and ASSIN 2" width="900"></p>

## What's in this repository

| Folder | Contents |
|---|---|
| [`training/`](training) | [`lfm3_post_training_mini.ipynb`](training/lfm3_post_training_mini.ipynb): every stage of the recipe in miniature (leak diagnosis, SFT with LoRA, on-policy distillation, GRPO, paired bootstrap), from the tutorial · [`think_mask.py`](training/think_mask.py): SFT labels that keep LFM3's generation prompt out of the loss |
| [`examples/`](examples) | Inference with [Transformers](examples/transformers_chat.py), [vLLM or llama.cpp with tool calling](examples/vllm_client.py), [running the GGUF on a laptop](examples/llama_cpp.md) (with measured speeds) and a [format check for quantized builds](examples/gguf_format_check.py) |
| [`eval/`](eval) | Scripts and profiles to reproduce the Portuguese results on the [Observatório Maritaca](https://github.com/maritaca-ai/observatorio-maritaca) harness, plus a tool to inspect raw answers |

The full-scale training pipeline is not published; the notebook runs each of its stages on a toy task, and the tutorial explains them.

## Quick start

**On a laptop, with llama.cpp** (Q4_K_M, about 1 GB; 127 tokens/s on an RTX 3050 Laptop GPU, 19 tokens/s on CPU only, [details](examples/llama_cpp.md#speed-on-a-laptop)):

```bash
llama-server -hf bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF:Q4_K_M --jinja -c 32768
```

**On a GPU, with vLLM** (v0.34.0 or later):

```bash
vllm serve fabriciocarraro/LFM3-1.7B-BR \
  --dtype bfloat16 --max-model-len 262144 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Both speak the OpenAI API (llama.cpp on port 8080, vLLM on 8000), and thinking is switched per request:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")  # llama.cpp: http://localhost:8080/v1
resp = client.chat.completions.create(
    model="fabriciocarraro/LFM3-1.7B-BR",
    messages=[{"role": "user", "content": "Resuma em uma frase o que é o Pix."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},  # True (default) = thinking mode
)
print(resp.choices[0].message.content)
```

## Results

Portuguese tests from the Observatório Maritaca harness. The best score in each row is in **bold**.

**With thinking (the default mode)**

| Benchmark | LFM3-1.7B-BR | LFM3-1.7B | Gemma 4 E2B | MiniCPM5-2B | Qwen3.5-2B¹ |
|---|:-:|:-:|:-:|:-:|:-:|
| Lumen PT (agentic safety)² | **98.1** | 76.8 | 96.4 | 75.2 | 92.6 |
| Structured Output | **98.6** | 98.4 | 93.6 | 97.0 | 67.9 |
| CAPITU (instructions) | **97.5** | 96.0 | 82.5 | 90.0 | 69.5 |
| CAPITU conversations | **98.0** | 94.0 | 73.0 | 84.0 | 59.0 |
| ASSIN 2 RTE | 91.3 | 87.2 | 91.7 | **92.5** | 87.9 |
| IFBench (English items) | 66.3 | **68.7** | 31.0 | 54.7 | 34.0 |
| MATH-PT | 85.1 | 85.4 | 76.5 | **88.7** | 78.1 |
| Prosa-PT² | 41.9 | 45.4 | **47.2** | 32.4 | 34.7 |
| BRoverbs | 58.5 | 40.8 | **70.1** | 46.2 | 49.0 |
| ENEM 2026³ | **85.6** | 84.7 | 82.0 | 82.0 | 83.8 |

**Without thinking**

| Benchmark | LFM3-1.7B-BR | LFM3-1.7B | Gemma 4 E2B | MiniCPM5-2B | Qwen3.5-2B |
|---|:-:|:-:|:-:|:-:|:-:|
| Lumen PT (agentic safety)² | **98.8** | 84.2 | 95.1 | 56.9 | 75.4 |
| Structured Output | **95.8** | 86.8 | 91.3 | 93.0 | 91.9 |
| CAPITU (instructions) | 72.5 | 73.0 | **81.0** | 77.5 | 59.5 |
| CAPITU conversations | **72.0** | 63.0 | 65.0 | 67.0 | 50.0 |
| ASSIN 2 RTE | **91.3** | 1.3⁴ | **91.3** | 87.0 | 88.7 |
| IFBench (English items) | 34.7 | 31.7 | 26.0 | **56.7** | 27.0 |
| MATH-PT | 83.1 | **84.6** | 74.3 | 73.2 | 34.3 |
| Prosa-PT² | 33.9 | 35.1 | **43.1** | 20.7 | 36.3 |
| BRoverbs | 40.2 | 22.0 | **58.8** | 32.9 | 35.3 |
| ENEM 2026³ | **65.8** | 63.1 | 58.6 | 50.5 | 63.1 |

1. With thinking, Qwen3.5-2B's output was capped at 64k tokens.
2. Judged by a local DeepSeek-V4.1-Flash-1017 with the harness's original prompts and rules. It is stricter than the GPT-4.1 judge of the official campaign, so these scores are not comparable with the published ones.
3. 111 text-only questions of the 2026 exam, held after the 7 Nov 2026 data cutoff, scored with a provisional answer key (95% CI about ±8 points).
4. Almost all format: see [the `</think>` leak](#the-think-leak) below. With the tag removed, the base model scores 87.3.

Against the base model, the significant differences (paired bootstrap, 95% CI) are: with thinking, the gain on BRoverbs and the loss on Prosa-PT (−3.4); without thinking, the gains on Structured Output, ASSIN 2 and BRoverbs.

**English, against the base model** (tests from Liquid's card; **bold** = significantly better, no bold = tie)

| Benchmark | BR, thinking | Base, thinking | BR, no thinking | Base, no thinking |
|---|:-:|:-:|:-:|:-:|
| IFEval (prompt strict) | 95.19 | 94.96 | **83.96** | 71.44 |
| IFBench (prompt loose) | 73.92 | 76.17 | **36.25** | 30.33 |
| BFCL V4 (without web search) | 54.79 | 53.61 | 43.30 | 42.24 |
| BFCL irrelevance | 81.93 | **85.02** | **82.38** | 79.22 |
| τ³-bench (4 domains) | 57.35 | **62.83** | 46.46 | **51.66** |
| RULER 128K | 69.40 | 70.27 | 71.80 | **74.00** |

BFCL and τ³-bench ran with local substitutes for paid components, so they are not comparable with Liquid's published numbers. Full details, safety results and limitations are on the [model card](https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR).

## The `</think>` leak

LFM3-1.7B has two modes, chosen by the chat template: with thinking, it reasons inside `<think>…</think>` and then answers; without thinking, the template hands it an empty, closed `<think></think>` and it should answer directly. In few-shot and multi-turn prompts without thinking, the base model often writes `</think>` in the middle of the answer anyway (`Sim</think>Sim`).

- On the official campaign's answers, 99.3% of the base model's non-thinking ASSIN 2 answers carry the tag, which is where the 1.3 comes from ([`eval/diagnose.py`](eval) shows it).
- With Liquid's Transformers code, an ASSIN 2 few-shot prompt leaked on 16 of 30 questions; the same questions asked in a single turn leaked on 0 of 30.
- `</think>` is a regular added token in the tokenizer (`"special": false`), so Transformers keeps it in the decoded text even with `skip_special_tokens=True`, while vLLM's reasoning parser strips it and leaves `NãoNão`. The same model gets different scores depending on the server.

After this post-training, ASSIN 2 without thinking scores 91.3. The leak is rare but not gone: 0 in 50 quick prompts, 3.8% of samples at temperature 0.7 on multiple-choice prompts. Quantization keeps the fix: on the tutorial's capitals test, the community Q8_0 GGUF matches the full-precision model and Q4_K_M leaked once in 60 answers ([details](examples/llama_cpp.md#does-quantization-keep-the-format)). It is also discussed on the base model's page: [LiquidAI/LFM3-1.7B discussion #20](https://huggingface.co/LiquidAI/LFM3-1.7B/discussions/20).

## Training

Starting from LFM3-1.7B (Liquid's post-training was not redone):

1. a narrow SFT on 68k examples: output format, tool use, agentic refusals paired with benign look-alike tasks, culture, context tasks and English replay;
2. on-policy distillation, with the base model as the teacher for conversation, to keep its chat quality;
3. DPO on the model's own answers, judged with per-prompt rubrics;
4. three rounds of GRPO with verifiable rewards (instructions, agent decisions, math, tool calls, not calling irrelevant tools, over-refusal), each followed by a short distillation from the base model to repair conversation;
5. a final broad repair distillation.

Every training example and teacher prompt was decontaminated against all Observatório tests, the ENEM bank, the English originals of translated tests and the dev sets, by n-grams and by embeddings (bge-m3).

**If you fine-tune LFM3 yourself:** keep the generation prompt out of the loss. The template's assistant markers include the `<think>` or `<think></think>` that the generation prompt already provides. Training on them teaches the model to close the thinking block right after opening it; in this project's first pilot, ASSIN 2 with thinking dropped 52.1 points and MATH-PT 41.7. [`training/think_mask.py`](training/think_mask.py) removes those tokens from the loss while keeping every assistant turn in it, and the [notebook](training/lfm3_post_training_mini.ipynb) shows the gotcha happening with `THINK_MASK = False`. A template-level fix is proposed in [LiquidAI/LFM3-1.7B discussion #38](https://huggingface.co/LiquidAI/LFM3-1.7B/discussions/38).

## License

The code in this repository is under the [Apache License 2.0](LICENSE). The model weights are a Derivative Work of LFM3-1.7B, distributed on Hugging Face under the LFM Open License v1.0.

## Citation

```bibtex
@misc{carraro2026lfm3br,
  title  = {LFM3-1.7B-BR: Brazilian Portuguese post-training of LFM3-1.7B},
  author = {Carraro, Fabrício},
  year   = {2026},
  url    = {https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR}
}
```
