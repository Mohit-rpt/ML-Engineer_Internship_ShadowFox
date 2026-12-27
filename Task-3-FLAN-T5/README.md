# Task 3 — FLAN-T5 Language Model Deployment
Advanced | NLP and model evaluation

[Notebook](FLAN_T5_Language_Model_Performance_Analysis.ipynb) • [Google FLAN-T5-small](https://huggingface.co/google/flan-t5-small)

**Objective:** Implement pretrained instruction-following inference and analyze the architecture, performance and capabilities of FLAN-T5-small.

**Evaluation:** 20 independently authored cases cover question answering, sentiment, arithmetic, summarization and translation. Compare greedy, beam search and nucleus sampling under consistent settings. Exact match and ROUGE-L F1 are reported separately, alongside latency, throughput and output length.

**Run:** Internet access is required on first execution to download the pretrained model. CPU works; GPU is optional. No API key or external evaluation dataset required. To enable the temporary Gradio UI, set `LAUNCH_DEMO = True` and rerun the optional demo cell. Only enable public sharing when intended.

**Outputs:** Benchmark predictions, quality tables, efficiency tables, prompt sensitivity and model metadata under `flan_t5_results/`. Real inference and results are generated on execution, not pre-populated.

**Limitation:** The small educational benchmark does not establish general model quality. Inspect answers manually. Credit: Google FLAN-T5, Apache 2.0.

## Run the web application

Install the requirements and run `python app.py` from this folder. Open http://127.0.0.1:8002. The model downloads on first use.

<!-- application-screenshots:start -->
## Application screenshots

Actual FLAN-T5 application screens before model loading. No inference or benchmark results are fabricated.

### Interactive NLP Lab

![Interactive NLP Lab](screenshots/interactive-nlp-lab.png)

### Benchmark Dashboard

![Benchmark Dashboard](screenshots/benchmark-dashboard.png)

### Decoding Comparator

![Decoding Comparator](screenshots/decoding-comparator.png)

### Architecture Inspector

![Architecture Inspector](screenshots/architecture-inspector.png)
<!-- application-screenshots:end -->
