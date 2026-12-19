# Laya-JA

[日本語](README.md) · English

Laya-JA adapts [Laya Multilingual](https://huggingface.co/convaiinnovations/laya-multilingual), a 322M-parameter decision model, to Japanese. It reads Japanese text and returns a choice, a binary probability, or a score from 0 to 5. This community project is independent of Convai Innovations.

## Results

We trained a single model for inference, commonsense reasoning, semantic similarity and grammatical acceptability using rank-16 LoRA across all encoder layers. It runs without an external language model at inference time. We evaluated all three models on the same questions.

| Task and evaluation set | Jev | Laya | Laya-JA |
|---|---:|---:|---:|
| JNLI inference (2,434) | 82.1% | 52.2% | **90.7%** (90.6–90.9) |
| JSICK inference (512) | 81.4% | 44.7% | **88.8%** (88.5–89.1) |
| JaNLI binary inference (512) | 95.3% | 58.4% | **99.9%** (99.6–100.0) |
| Jamp temporal inference (348) | **77.3%** | 44.3% | 76.4% (74.7–77.9) |
| JSeM semantic inference (384) | **77.3%** | 50.0% | 65.4% (64.8–66.1) |
| Original held-out inference questions (36) | **100.0%** | 38.9% | 54.6% (47.2–63.9) |
| JCommonsenseQA, five choices (1,119) | **96.9%** | 54.6% | 70.5% (70.0–70.8) |
| JSTS semantic similarity, Pearson r | 0.899 | 0.601 | **0.911** (0.910–0.911) |
| JCoLA in-domain, MCC | **0.236** | −0.005 | 0.183 (0.164–0.206) |
| JCoLA out-of-domain, MCC | **0.572** | 0.005 | 0.304 (0.239–0.352) |

- **Jev** is TypeSafe AI’s proprietary model (`jev-1.14.0`) that Laya aims to reproduce. We sent the same instructions and options to the API on November 12, 2026, without examples or additional training.
- **Laya** is the upstream open-source multilingual model without additional training.
- **Laya-JA** uses the same Japanese LoRA adaptation for all tasks. Results show the mean across three seeds, with the minimum and maximum in parentheses.
- Bold marks the higher of Jev and Laya-JA.

### How to read the comparison

Laya-JA improved on Laya on every row. On the four rows where it outscored Jev (JNLI, JSICK, JaNLI and JSTS), Laya-JA trained on the corresponding corpus’s training split. We did not fine-tune Jev on those splits.

The gap remains substantial on the 36 original questions. Jev answered all 36 correctly and Laya-JA answered 17–23 correctly. Jev also led by about 26 percentage points on five-choice commonsense questions.

JaNLI training examples used the same sentence patterns as the evaluation set. The JSeM training examples were distinct from its evaluation questions. The 36 original questions are public in this repository but were excluded from training and model selection.

We evaluated Laya and Laya-JA in float32 on a GPU. See [LoRA experiments and reproduction steps](LORA.md) for comparisons with the earlier head-only models.

Results: [Inference](results/lora-nli-all.json) · [Task-specific and unified models](results/lora-tasks.json) · [Jev](results/jev.json)

## Speed

Laya-JA runs locally. Merging the LoRA weights into the base model keeps inference speed close to Laya’s.

| Setup | Laya-JA | Laya |
|---|---:|---:|
| A100 GPU, single request | 38 ms (p95 40 ms) | 38 ms |
| A100 GPU, batch of 64 | 558 questions/s | 573 questions/s |
| CPU, four threads, single request | 128 ms (p95 135 ms) | 130 ms |
| CPU, one thread, single request | 270 ms (p95 290 ms) | 264 ms |

Single-request figures are median times from one run per inference question (300 on GPU, 60 on CPU), in float32. See [timings](results/speed.json) and `speed_bench.py`.

TypeSafe AI reports 70–500 ms per Jev API request including network time. On the same day, we sent about 9,800 questions with eight concurrent requests and measured a mean of about 0.25 seconds per request. These network-inclusive times are not directly comparable to local computation times.

## Quick start

Python 3.12 and a CPU are sufficient. The first run downloads roughly 644 MB of weights and a tokenizer from Hugging Face. Public models require no API key.

```bash
git clone https://github.com/nozomugit/laya-ja.git
cd laya-ja
python3.12 -m venv .venv
source .venv/bin/activate
python install.py
```

### Unified LoRA model

The weights used in the table are available at [Nozomu/laya-ja](https://huggingface.co/Nozomu/laya-ja). This example uses the seed-42 adapter.

```bash
ADAPTER=$(python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Nozomu/laya-ja', 'adapters/unified-s42.safetensors'))")
python predict.py lora-nli --adapter "$ADAPTER" '月曜に資料を送り、水曜に返事を受け取った。' '資料を送ったのは返事を受け取る前だ。'
```

### Original head-only models

```bash
python predict.py jnli '整理券の所持者は全員入場できる。秋さんは持っていない。' '秋さんは入場できる。'
python predict.py jcommonsenseqa '鉛筆で書いた線を消すために使うものは？' '定規' '消しゴム' '封筒' '電卓' '切手'
python predict.py jcola '机の上に本がある。'
python predict.py jsts '男性が犬の散歩をしている。' '男性が犬を連れて歩いている。'
```

The first head-only example says that everyone with a numbered ticket can enter and that Aki has no ticket. Whether Aki can enter is **undetermined**. The released inference head incorrectly predicted contradiction (about 0.75). Run the command to inspect the prediction and probabilities. On Windows, activate the environment with `.venv\Scripts\activate`.

| Weights | Laya output type | Decision |
|---|---|---|
| `jnli` | choice | Entailment, contradiction or neutral |
| `jcommonsenseqa` | choice | One of five answers to a Japanese commonsense question |
| `jcola` | noul | Probability of JCoLA acceptability label 1 |
| `jsts` | score | Expected semantic similarity on a 0–5 scale |

In Python, use `from laya_ja import load, query, nli_request`, then `agent = load("jnli")` and `query(agent, *nli_request(premise, hypothesis))` with Japanese strings. This calls the upstream `Agent.predict`. We evaluated choices, binary probabilities and similarity scores. We did not retrain or evaluate the accompanying action field. See `laya_ja.py` for prompts and scales. To use local base weights, run `python predict.py --model-path /path/to/base jnli ...`.

## Earlier experiments

- [Four Japanese reasoning tasks with external models](FOUR_TASKS.md) — Jamp 85.1%, JCommonsenseQA 89.9%, JSeM 79.4%, original 36 questions 91.7%. These runs used external 27B and 35B models depending on the task.
- [Semantic inference](SEMANTIC_VOTE.md) — A Laya-only model trained to identify edits compared with a system using external models.
- [Experiments targeting 95%](TARGET95.md) — Wikipedia reading comprehension, JaNLI, JSTS and other tasks. We did not reach 95% across all tasks.
- [Five-choice Wikipedia reading comprehension](GROUNDED_QA.md) — The dedicated `grounded-qa` model scored 85.4% on 70 held-out articles.
- [Multi-corpus experiments](MULTICORPUS.md) — `jnli-specialist`, `multicorpus-nli` and `reading-qa`.
- [Initial release](INITIAL.md) — Head-only results and reproduction steps.

## Sources and licensing

Code is licensed under Apache-2.0. Distributed adapters and original evaluation examples are licensed under CC BY-SA 4.0. Obtain the base model from upstream. See [NOTICE](NOTICE) for data credits and licenses.

- [Laya upstream](https://github.com/NandhaKishorM/laya) · [Laya Multilingual model card](https://huggingface.co/convaiinnovations/laya-multilingual)
- [JGLUE — Kurihara, Kawahara & Shibata](https://github.com/yahoojapan/JGLUE)
- [JCoLA — Someya, Sugimoto & Oseki](https://github.com/osekilab/JCoLA)

JCoLA scores measure agreement with the corpus labels. They do not assess dialects, regional usage or naturalness in everyday speech. In JNLI, the neutral label describes the relationship between premise and hypothesis. It does not mean the model abstains because it is uncertain.
