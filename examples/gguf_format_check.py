"""Check that a quantized build keeps the non-thinking format: the tutorial's capitals test on llama.cpp.

Each of 20 Brazilian state capitals is asked with 0, 2 and 6 solved examples before it, without
thinking. The script counts leaked "</think>" tags, answers that think out loud, and clean correct
answers. It uses llama-server's raw /completion endpoint, so no reasoning parser can hide a leak.

Start the server with the quant you want to check (see examples/llama_cpp.md), then:

    python examples/gguf_format_check.py

Requires transformers >= 5 (only for the tokenizer's chat template).
"""
import json
import os
import urllib.request

from transformers import AutoTokenizer

SERVER = os.environ.get("LLAMA_SERVER", "http://localhost:8080")
tok = AutoTokenizer.from_pretrained("fabriciocarraro/LFM3-1.7B-BR", trust_remote_code=True)

CAPITALS = {
    "Acre": "Rio Branco", "Alagoas": "Maceió", "Amapá": "Macapá", "Amazonas": "Manaus", "Bahia": "Salvador",
    "Ceará": "Fortaleza", "Espírito Santo": "Vitória", "Goiás": "Goiânia", "Maranhão": "São Luís",
    "Mato Grosso": "Cuiabá", "Mato Grosso do Sul": "Campo Grande", "Minas Gerais": "Belo Horizonte",
    "Pará": "Belém", "Paraíba": "João Pessoa", "Paraná": "Curitiba", "Pernambuco": "Recife", "Piauí": "Teresina",
    "Rio de Janeiro": "Rio de Janeiro", "Rio Grande do Norte": "Natal", "Rio Grande do Sul": "Porto Alegre",
    "Rondônia": "Porto Velho", "Roraima": "Boa Vista", "Santa Catarina": "Florianópolis",
    "São Paulo": "São Paulo", "Sergipe": "Aracaju", "Tocantins": "Palmas",
}
STATES = list(CAPITALS)
SHOTS, TEST = STATES[:6], STATES[6:]  # 6 for the few-shot, 20 for the test


def build_conversation(state, n_shots):
    conversation = []
    # in Portuguese on purpose: "What is the capital of {state}? Answer only with the name."
    for e in SHOTS[:n_shots]:
        conversation += [{"role": "user", "content": f"Qual é a capital de {e}? Responda só com o nome."},
                         {"role": "assistant", "content": CAPITALS[e]}]
    return conversation + [{"role": "user", "content": f"Qual é a capital de {state}? Responda só com o nome."}]


def complete(prompt):
    # The model's default sampling (generation_config.json), not llama.cpp's.
    body = {"prompt": prompt, "n_predict": 256, "temperature": 0.1, "top_k": 50, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.1, "seed": 0, "cache_prompt": True}
    req = urllib.request.Request(f"{SERVER}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["content"]


if __name__ == "__main__":
    for n in (0, 2, 6):
        leaked = out_loud = correct = 0
        for state in TEST:
            # The rendered prompt keeps the template's <|startoftext|>: these GGUFs don't add BOS on their own.
            prompt = tok.apply_chat_template(build_conversation(state, n), add_generation_prompt=True,
                                             tokenize=False, enable_thinking=False)
            answer = complete(prompt)
            leaked += "</think>" in answer
            out_loud += "</think>" not in answer and "\n" in answer.strip()
            correct += answer.strip().rstrip(".") == CAPITALS[state]
        print(f"{n} examples: leaked {leaked} | thinking out loud {out_loud} | clean and correct {correct} (out of 20)")
