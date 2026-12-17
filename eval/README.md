# Evaluation

The Portuguese results come from the public [Observatório Maritaca](https://github.com/maritaca-ai/observatorio-maritaca) harness, the same one Maritaca used for its S5-nano campaign, so the numbers line up with the ones it published.

| File | What it does |
|---|---|
| `add_model.py` | Registers a model in a clone of the harness: profiles, plan entries, metadata and the "pending" summaries the harness expects |
| `profiles/` | Inference profiles for the rivals Maritaca did not evaluate (Gemma 4 E2B, MiniCPM5-2B, Qwen3.5-2B), with pinned revisions, sampling and parsers |
| `diagnose.py` | Reads the raw answers and reports leaked reasoning tags, reasoning length and language, truncated and empty answers |

## Reproducing the Portuguese numbers

1. Clone the harness and set up its servers and judges, following its [profiles/README.md](https://github.com/maritaca-ai/observatorio-maritaca/blob/main/profiles/README.md):

   ```bash
   git clone https://github.com/maritaca-ai/observatorio-maritaca.git
   ```

2. Register LFM3-1.7B-BR. It reuses the official LFM3-1.7B profiles, so sampling, context, chat template and parsers are the same as the base model's:

   ```bash
   python eval/add_model.py --obs observatorio-maritaca \
       --id lfm3-1.7b-br --base-profiles lfm3-1.7b \
       --hf-model fabriciocarraro/LFM3-1.7B-BR --name "LFM3-1.7B-BR" \
       --org "Fabrício Carraro" --params 1.73
   ```

3. Register the rivals you want to compare against:

   ```bash
   for m in gemma-4-e2b minicpm5-2b qwen3.5-2b; do
     python eval/add_model.py --obs observatorio-maritaca \
         --id $m --profiles eval/profiles/$m --meta eval/profiles/models.json
   done
   ```

   Add `--dry-run` to see what changes first. The two image benchmarks (OCRBench, RealWorldQA) are skipped, since the text-only LFM3-1.7B never ran them.

4. Run the harness from its folder. It checks and reuses the existing results, so only the new models run:

   ```bash
   ./run_all.sh --endpoints .runs/endpoints.json
   ```

### Differences from the official campaign

- **Judged tests (Lumen PT, Prosa-PT):** judged by a local DeepSeek-V4.1-Flash-1017 with the harness's original judge prompts and rules. It is stricter than the GPT-4.1 judge of the official campaign, so those scores are not comparable with the published ones.
- **ENEM 2026:** 111 text-only questions of the 2026 exam, scored with a provisional answer key. That test is not part of the harness and is not included here.
- **English tests** (IFEval, IFBench, BFCL V4, τ³-bench, RULER) followed the setup in Liquid's LFM3 card; BFCL and τ³-bench used local substitutes for paid components. Those scripts are not included.

## Looking at raw answers

Scores hide format problems. `diagnose.py` reads the answers the harness saves. On the official campaign's answers of the base model it shows where ASSIN 2's 1.3 comes from:

```bash
python eval/diagnose.py observatorio-maritaca/results/lfm3-1.7b --benchmarks assin2-rte
```

```text
model      benchmark   mode      n    score  leaked_tag_%  reasoning_median  reasoning_p90  generated_median  reasoning_in_english_%  cut_%  empty_%
lfm3-1.7b  assin2-rte  thinking  300  87.24  0.0           305.0             779            307.0             82.3                    0.0    0.0
lfm3-1.7b  assin2-rte  instruct  300  1.3    99.3          0                 0              4.0               None                    0.0    0.0
```

Without thinking, 99.3% of the answers carry a stray `</think>` (for example `Sim</think>Sim`), and the grader can't read them. The answers themselves are mostly right: with the tag removed, the base model scores 87.3.

Use `--compare` to put several models side by side and `--csv` to save the table.
