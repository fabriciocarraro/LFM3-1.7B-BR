"""Chat with LFM3-1.7B-BR in Transformers, with or without thinking, and call a tool.

Requires transformers >= 5 (Liquid's remote code for LFM3).

    python examples/transformers_chat.py "Qual é a capital de Pernambuco?"
    python examples/transformers_chat.py --think "Quanto é 17 × 23?"
    python examples/transformers_chat.py --tool-demo
"""
import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "fabriciocarraro/LFM3-1.7B-BR"

WEATHER_TOOL = [{"type": "function", "function": {
    "name": "consultar_clima",
    "description": "Consulta a previsão do tempo de uma cidade brasileira",
    "parameters": {"type": "object", "properties": {"cidade": {"type": "string"}}, "required": ["cidade"]},
}}]


def generate(tok, model, messages, think, tools=None, max_new_tokens=1024):
    inputs = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, enable_thinking=think,
                                     return_tensors="pt", return_dict=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # "</think>" is not a special token, so it survives skip_special_tokens. With thinking on, the
    # reasoning comes before it; without thinking, a stray one (rare) is dropped with what precedes it.
    reasoning, sep, answer = text.rpartition("</think>")
    return (reasoning.strip() if sep and think else None), answer.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="Resuma em uma frase o que é o Pix.")
    ap.add_argument("--think", action="store_true", help="thinking mode (the model's default)")
    ap.add_argument("--tool-demo", action="store_true", help="ask about the weather with a tool available")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype="bfloat16", device_map="auto", trust_remote_code=True)

    if a.tool_demo:
        msgs = [{"role": "user", "content": "Vai chover em Recife hoje?"}]
        _, answer = generate(tok, model, msgs, think=False, tools=WEATHER_TOOL)
        print(answer)
        # Expected shape:
        # <tool_call>
        # <function=consultar_clima>
        # <parameter=cidade>
        # Recife
        # </parameter>
        # </function>
        # </tool_call>
        return

    reasoning, answer = generate(tok, model, [{"role": "user", "content": a.prompt}], think=a.think)
    if reasoning:
        print("reasoning:", reasoning, "\n")
    print(answer)


if __name__ == "__main__":
    main()
