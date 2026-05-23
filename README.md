# 🤖 Academic Chatbot — Deep Learning QA

An extractive Question Answering chatbot that answers questions about Deep Learning concepts in Spanish, powered by **XLM-RoBERTa** fine-tuned on SQuAD2 and served through a **Gradio** interface. Built as a final project for the Deep Learning course at Universidad de Cundinamarca.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![HuggingFace](https://img.shields.io/badge/HuggingFace-XLM--RoBERTa-FFD21E?style=flat-square&logo=huggingface)
![Gradio](https://img.shields.io/badge/Gradio-5.0-FF6B6B?style=flat-square)
![F1 Score](https://img.shields.io/badge/F1_Score->70%25-success?style=flat-square)
![Exact Match](https://img.shields.io/badge/Exact_Match->50%25-success?style=flat-square)

---

## How it works

The system follows a two-stage pipeline:

1. **Context Retrieval** — Jaccard similarity over NLTK-preprocessed tokens selects the most relevant knowledge context from a curated FAQ of 15 topics and 53 Q&A pairs.
2. **Answer Extraction** — `deepset/xlm-roberta-base-squad2` extracts the answer span directly from the retrieved context, eliminating hallucinations entirely.

```
User question
     │
     ▼
Jaccard retrieval → Best context
     │
     ▼
XLM-RoBERTa QA → Extracted answer + confidence score
     │
     ▼
Gradio interface (public link via share=True)
```

## Results

| Metric | Value |
|--------|-------|
| F1 Score (avg) | **> 0.70** |
| Exact Match | **> 0.50** |
| Model confidence (avg) | **> 0.60** |
| Train / Test split | 80 / 20 |

Best performance on short, precise answers (Activation Functions, Dropout, Backpropagation). Expected lower scores on longer descriptive topics (Transformers, NLP/Embeddings) due to token-level metric behavior.

## Topics covered

> Deep Learning · Neural Networks · Backpropagation · CNN · RNN/LSTM · Transformers · BERT/GPT · Overfitting/Underfitting · Activation Functions · Optimizers · Transfer Learning · NLP/Embeddings · Hyperparameters · Loss Functions · Dropout/Regularization

## Stack

| Component | Technology |
|-----------|-----------|
| QA Model | `deepset/xlm-roberta-base-squad2` |
| Fine-tuning | AdamW · 3 epochs · lr 2e-5 |
| Context retrieval | Jaccard similarity (NLTK) |
| Interface | Gradio `gr.Blocks()` |
| Dataset format | SQuAD-compatible JSON |
| Runtime | Google Colab (T4 GPU) |

## Notebook structure

```
Step 1 — Install dependencies
Step 2 — Build SQuAD-format dataset (15 contexts, 53 Q&A pairs)
Step 3 — NLTK preprocessing pipeline (lowercase, stopwords, tokenization)
Step 4 — Load XLM-RoBERTa from HuggingFace Hub
Step 4.5 — Fine-tuning on academic dataset (AdamW, 3 epochs)
Step 5 — Chatbot inference with Jaccard context retrieval
Step 6 — Evaluation: F1 Score + Exact Match (SQuAD protocol)
Step 7 — Matplotlib visualizations (4-panel evaluation dashboard)
Step 8 — Gradio interface with conversation history and example questions
```

## Run it

You'll need a [HuggingFace token](https://huggingface.co/settings/tokens) (read-only) for model authentication.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ja1deR/academic-chatbot-qa/blob/main/Chatbot_DeepLearning_UDEC.ipynb)

## Author

**Jaider Romero** · Systems Engineering · Universidad de Cundinamarca  
[LinkedIn](https://www.linkedin.com/in/jaiderromeroudec/) · [jaiderromero8@gmail.com](mailto:jaiderromero8@gmail.com)
