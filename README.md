# From internet text to an AI assistant

Case work for *AI in Accounting and Business* (SDU). Each folder holds the files from one step.

## Checklist

### 1. Training data — `1-training-data/`
- [ ] `fineweb_sample.json`
- [ ] `fineweb_corpus.txt`

### 2. Text representation — `2-text-representation/`
- [ ] `fineweb_bits.txt`
- [ ] `fineweb_bytes.txt`
- [ ] `fineweb_tokens.txt`

### 3. Train a small model — `3-train-small-model/`
- [ ] Training scripts + `requirements.txt`
- [ ] Training log, loss plot, generated samples, model checkpoint
- [ ] `sky_completions.txt`
- [ ] `corpus_completions.txt`

### 4. Base model and assistant — `4-base-vs-assistant/`
- [ ] Base vs. instruct: *What is 2+2?* and *Paris landmarks* (3 runs each)
- [ ] *Why is the sky blue?* — plain vs. Human/Assistant conversation
- [ ] Knowledge cutoff: Nobel Prize 2020 vs. 2026 (+ source check)

### 5. Supervised fine-tuning — `5-supervised-fine-tuning/`
- [ ] `conversations.json`

### 6. Hallucinations, thinking and tools — `6-hallucinations-thinking-tools/`
- [ ] Obscure article: 5 questions without / with the article
- [ ] *Who created you?* vs. model documentation
- [ ] Retailer profit: final answer only / show calculation × thinking / non-thinking model (+ model names)
- [ ] 9.11 vs 9.9, r's in *strawberry*, every 3rd char of *Ubiquitous* — plain vs. executed code

### 7. Run a model locally — `7-local-model/`
- [ ] `local_model.png`

## Notes / observations
_(What surprised me, what I would answer at the oral exam.)_
