# Running LFM3-1.7B-BR on a laptop with llama.cpp

The community published GGUF builds of LFM3-1.7B-BR:

| Repository | Notes |
|---|---|
| [bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF](https://huggingface.co/bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF) | From IQ2_M (0.65 GB) to bf16; Q4_K_M is 1.12 GB and Q8_0 1.85 GB |
| [mradermacher/LFM3-1.7B-BR-i1-GGUF](https://huggingface.co/mradermacher/LFM3-1.7B-BR-i1-GGUF) | imatrix quants |
| [mradermacher/LFM3-1.7B-BR-GGUF](https://huggingface.co/mradermacher/LFM3-1.7B-BR-GGUF) | static quants |
| [nerun/LFM3-1.7B-BR-GGUF](https://huggingface.co/nerun/LFM3-1.7B-BR-GGUF) | |

## Server

`--jinja` makes llama.cpp use the model's own chat template, which is what switches thinking on and off:

```bash
llama-server -hf bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF:Q4_K_M --jinja -c 32768
```

The server speaks the OpenAI API on port 8080, and thinking is chosen per request (`extra_body={"chat_template_kwargs": {"enable_thinking": False}}`). The same client used for vLLM works:

```bash
BASE_URL=http://localhost:8080/v1 python examples/vllm_client.py
```

That runs a non-thinking answer, a thinking answer (llama.cpp returns the reasoning in `reasoning_content`) and a tool call, which llama.cpp parses into `tool_calls`.

## Interactive chat

```bash
llama-cli -hf bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF:Q4_K_M --jinja
```

## Speed on a laptop

Measured with `llama-bench` (llama.cpp build b13418, CUDA 12.4 binaries for Windows), 5 runs on the GPU and 3 on the CPU:

| Quant | Hardware | Prompt (pp512) | Generation (tg128) |
|---|---|:-:|:-:|
| Q4_K_M | NVIDIA RTX 3050 Laptop GPU, 4 GB | 5,118 tokens/s | 127 tokens/s |
| Q8_0 | NVIDIA RTX 3050 Laptop GPU, 4 GB | 5,541 tokens/s | 76 tokens/s |
| Q4_K_M | AMD Ryzen 7 5800H, CPU only (8 threads) | 213 tokens/s | 19 tokens/s |

Both quants fit entirely in the 4 GB of the laptop GPU (`-ngl 99`). For comparison, the bf16 weights in Transformers (5.20.2, PyTorch 2.11) also fit on that GPU, with a 3.6 GB peak, and generate about 27 tokens/s at batch 1.

## Does quantization keep the format?

The tutorial's capitals test, without thinking: 20 questions, each asked after 0, 2 and 6 solved examples. [`gguf_format_check.py`](gguf_format_check.py) runs it against llama-server.

| Build | Leaked `</think>` (0 / 2 / 6 examples) | Clean and correct, out of 20 (0 / 2 / 6) |
|---|:-:|:-:|
| bf16, Transformers (the tutorial's run, reproduced on the laptop above) | 0 / 0 / 0 | 17 / 17 / 18 |
| Q8_0, llama.cpp | 0 / 0 / 0 | 17 / 17 / 18 |
| Q4_K_M, llama.cpp | 0 / 0 / 1 | 17 / 18 / 17 |
| *base LFM3-1.7B, bf16 (from the tutorial)* | *14 / 19 / 17* | *1 / 0 / 0* |

Q8_0 matches the full-precision model on this test; Q4_K_M leaked once with 6 examples. If the output goes straight to a parser or to text-to-speech, prefer Q8_0, or drop everything up to a `</think>` that has no opening tag.

**If you send raw prompts to `/completion`:** these GGUFs don't add the `<|startoftext|>` token on their own, so keep it at the start of the prompt, as the chat template renders it. The chat endpoint with `--jinja` already does this.

## Sampling

The model keeps the base model's defaults: `temperature=0.1, top_k=50, repetition_penalty=1.1` for general use. For math, Liquid recommends `temperature=1.0, top_p=0.95, top_k=20`. llama.cpp has its own defaults, so pass these in the request (or with `--temp`, `--top-k` and `--repeat-penalty` on the server).
