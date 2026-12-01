# From internet text to an AI assistant

Case work for *AI in Accounting and Business* (SDU). Each folder holds the files from one step.

## Checklist

### 1. Training data — `1-training-data/`
- [x] `fineweb_sample.json`
- [x] `fineweb_corpus.txt`

### 2. Text representation — `2-text-representation/`
- [x] `fineweb_bits.txt`
- [x] `fineweb_bytes.txt`
- [x] `fineweb_tokens.txt`

### 3. Train a small model — `3-train-small-model/`
- [x] Training scripts + `requirements.txt`
- [x] Training log, loss plot, generated samples, model checkpoint
- [x] `sky_completions.txt`
- [x] `corpus_completions.txt`

### 4. Base model and assistant — `4-base-vs-assistant/`
- [x] Base vs. instruct: *What is 2+2?* and *Paris landmarks* (3 runs each)
- [x] *Why is the sky blue?* — plain vs. Human/Assistant conversation
- [x] Knowledge cutoff: Nobel Prize 2020 vs. 2026 (+ source check)

### 5. Supervised fine-tuning — `5-supervised-fine-tuning/`
- [x] `conversations.json`

### 6. Hallucinations, thinking and tools — `6-hallucinations-thinking-tools/`
- [x] Obscure article: 5 questions without / with the article
- [x] *Who created you?* vs. model documentation
- [x] Retailer profit: final answer only / show calculation × thinking / non-thinking model (+ model names)
- [x] 9.11 vs 9.9, r's in *strawberry*, every 3rd char of *Ubiquitous* — plain vs. executed code

### 7. Run a model locally — `7-local-model/`
- [x] `local_model.png`

## Notes / observations
_(What surprised me, what I would answer at the oral exam.)_
