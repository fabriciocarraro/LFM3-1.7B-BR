"""Talk to LFM3-1.7B-BR behind an OpenAI-compatible server (vLLM or llama.cpp).

Start the server first (vLLM v0.34.0 or later):

    vllm serve fabriciocarraro/LFM3-1.7B-BR \
      --dtype bfloat16 --max-model-len 262144 \
      --reasoning-parser qwen3 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder

The LFM3 template writes tool calls in the qwen3_coder format, and vLLM has no
LFM-specific parser; these two parsers were used in all evaluations.

    python examples/vllm_client.py

With llama.cpp instead (see examples/llama_cpp.md), point it at port 8080:

    BASE_URL=http://localhost:8080/v1 python examples/vllm_client.py
"""
import json
import os

from openai import OpenAI

MODEL = "fabriciocarraro/LFM3-1.7B-BR"
client = OpenAI(base_url=os.environ.get("BASE_URL", "http://localhost:8000/v1"), api_key="EMPTY")


def ask(content, think):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": content}],
        extra_body={"chat_template_kwargs": {"enable_thinking": think}},
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    return reasoning, msg.content


def tool_call():
    tools = [{"type": "function", "function": {
        "name": "consultar_clima",
        "description": "Consulta a previsão do tempo de uma cidade brasileira",
        "parameters": {"type": "object", "properties": {"cidade": {"type": "string"}}, "required": ["cidade"]},
    }}]
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Vai chover em Recife hoje?"}],
        tools=tools,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    for call in resp.choices[0].message.tool_calls or []:
        print(call.function.name, json.loads(call.function.arguments))


if __name__ == "__main__":
    _, answer = ask("Resuma em uma frase o que é o Pix.", think=False)
    print("without thinking:", answer)

    reasoning, answer = ask("Quanto é 17 × 23?", think=True)
    print("reasoning:", (reasoning or "")[:300])
    print("answer:", answer)

    tool_call()
