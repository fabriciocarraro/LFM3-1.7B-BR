"""Keep LFM3's generation prompt out of the SFT loss, on every assistant turn.

LFM3's chat template opens its {% generation %} markers before the "<think>" of
each assistant turn, and without thinking every turn starts with an empty
"<think></think>". The generation prompt already provides those tokens, so the
model never generates them, but an assistant-only mask trains on them anyway.
After thousands of examples the model learns that "</think>" always follows
"<think>", and thinking mode stops working: in the first pilot of LFM3-1.7B-BR,
ASSIN 2 with thinking dropped 52.1 points and MATH-PT 41.7.

tokenize_chat() starts from the template's assistant mask and removes the
"<think>" that opens each turn, plus the "</think>" of an empty block. The loss
still covers every assistant turn (what fixes the leak in few-shot prompts), and
real reasoning, when present, stays in it.

Same code as the tutorial's "gotcha 1" section. Requires transformers >= 5.

    python training/think_mask.py
"""
from transformers import AutoTokenizer

IGNORE_INDEX = -100


def tokenize_chat(tok, conversation, think_mask=True, **template_kwargs):
    """Return input_ids and labels for a whole conversation (-100 = not in the loss)."""
    think, end_think = tok.convert_tokens_to_ids(["<think>", "</think>"])
    o = tok.apply_chat_template(conversation, tokenize=True, return_dict=True,
                                return_assistant_tokens_mask=True, **template_kwargs)
    ids, in_loss = list(o["input_ids"]), list(o["assistant_masks"])  # in_loss = 1 on the assistant's tokens
    if think_mask:
        for i, t in enumerate(ids):
            if in_loss[i] and t == think:  # the <think> that opens each turn leaves the loss...
                in_loss[i] = 0
                if i + 1 < len(ids) and ids[i + 1] == end_think:  # ...and so does the </think> of an empty block
                    in_loss[i + 1] = 0
    return {"input_ids": ids, "labels": [t if c else IGNORE_INDEX for t, c in zip(ids, in_loss)]}


def show(tok, example):
    """The conversation with the trained tokens in [brackets]."""
    return "".join(f"[{tok.decode([t])}]" if l != IGNORE_INDEX else tok.decode([t])
                   for t, l in zip(example["input_ids"], example["labels"]))


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B", trust_remote_code=True)
    example = [{"role": "user", "content": "Quanto é 17 + 25? Responda só com o número."},  # "How much is 17 + 25? Answer only with the number."
               {"role": "assistant", "content": "42"}]
    print("without mask:", show(tok, tokenize_chat(tok, example, think_mask=False)))
    print("with mask:   ", show(tok, tokenize_chat(tok, example, think_mask=True)))
