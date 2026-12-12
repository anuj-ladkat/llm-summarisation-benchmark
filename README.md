# LLM Summarisation Benchmark

A reproducible benchmark comparing a frequency-based extractive summariser with two transformer models, PEGASUS and FLAN-T5, on 500 CNN/DailyMail news articles. Each method is scored with ROUGE, BLEU and BERTScore, and the results are compared per article as well as on average.

Built for the SCC453 Natural Language Processing module of my MSc in Artificial Intelligence at Lancaster University.

## Results

Mean scores over 500 articles from the CNN/DailyMail 3.0.0 test split (ROUGE and BERTScore are F1 unless marked).

| Metric | Extractive (TF-IDF + MMR) | PEGASUS | FLAN-T5 |
| --- | --- | --- | --- |
| ROUGE-1 | 0.309 | **0.355** | 0.272 |
| ROUGE-2 | 0.115 | **0.151** | 0.093 |
| ROUGE-L | 0.211 | **0.263** | 0.199 |
| BLEU-4 | 7.63 | **11.25** | 7.59 |
| BERTScore-P | 0.529 | **0.564** | 0.537 |
| BERTScore-R | 0.607 | **0.612** | 0.533 |
| BERTScore-F1 | 0.564 | **0.585** | 0.533 |

Main findings:

- PEGASUS, which is pre-trained for summarisation, leads on every metric.
- Per article, PEGASUS beat the extractive baseline on 66.0% of articles; FLAN-T5 did so on only 44.4%.
- The general-purpose instruction-tuned model (FLAN-T5) falls behind the extractive baseline on most metrics, so task-specific pretraining matters more than instruction tuning here.
- The extractive baseline stays competitive on recall and has no hallucination risk, which makes it a reasonable choice when compute is limited or factual fidelity matters most.

Limitations: one English news dataset, 500 samples, automatic metrics only (no human or factual-consistency evaluation), and generation settings were not tuned per model.

![Metric comparison](results/figures/metric_comparison.png)

## Methods

**Extractive baseline.** Sentences are scored by TF-IDF relevance (unigrams and bigrams), sentence position, a length penalty and an optional named-entity boost, then selected with Maximal Marginal Relevance (MMR) to reduce redundancy. Preprocessing uses NLTK tokenisation, stopword removal and WordNet lemmatisation.

**Abstractive models.** `google/pegasus-cnn_dailymail` and `google/flan-t5-base` from Hugging Face Transformers. Inputs are truncated to 1,024 tokens and decoded with beam search (4 beams, length penalty 2.0). Abstractive inputs get minimal cleaning so casing, punctuation and entities are kept for the tokeniser.

**Evaluation.**

- ROUGE-1, ROUGE-2 and ROUGE-L for content overlap
- BLEU-1 to BLEU-4 for n-gram precision
- BERTScore precision, recall and F1 for semantic similarity
- Per-article score distributions, pairwise scatter plots, a difference heatmap and summary-length analysis

## Repository layout

```
config.py          Settings for the dataset, models, evaluation and output paths
data_loader.py     Loads and samples CNN/DailyMail from Hugging Face datasets
preprocess.py      Text cleaning, tokenisation, lemmatisation
extractive.py      TF-IDF + MMR extractive summariser
llm.py             PEGASUS and FLAN-T5 summarisation
evaluation.py      ROUGE, BLEU and BERTScore
experiments.py     Experiment runner
visualization.py   Charts and comparisons
utils.py           Helpers
main.py            Runs the full pipeline end to end
results/           Scores, analysis report, figures and all generated summaries
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # optional, for the named-entity boost
python main.py
```

The sample size and model settings are in `config.py`. A GPU is strongly recommended for the abstractive models and BERTScore. NLTK resources download automatically on first run.

## Author

Anuj Ladkat, MSc Artificial Intelligence, Lancaster University
