# NLP Text Generation & Classification

**Individual Assignment — Deep Learning & Generative AI, Imperial College Business School**

An end-to-end NLP pipeline built from scratch on the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset (568K reviews). The project covers custom tokenisation, statistical language modelling, deep-learning-based text generation, and adversarial discrimination — all implemented in a single Jupyter notebook.

---

## Key Results

| Component | Metric | Value |
|-----------|--------|-------|
| BPE Tokeniser | Vocabulary size | 8,000 subword tokens |
| Trigram Model | Perplexity (5K held-out) | 677.16 |
| LSTM Model | Perplexity (5K held-out) | 105.95 (**84.4% reduction**) |
| CNN Discriminator | Test Accuracy | **91%** (F1 = 0.91) |

---

## Project Structure

```
├── project.ipynb          # Main notebook — full pipeline implementation
├── README.md              # This file
├── saved_models/          # Trained model checkpoints (gitignored)
│   ├── bpe_tokenizer.pkl
│   ├── tokenized_corpus.pkl
│   ├── trigram_lm.pkl
│   ├── lstm_language_model.keras
│   └── discriminator.keras
└── Reviews.csv            # Dataset (gitignored, download separately)
```

---

## Pipeline Overview

```
Reviews.csv (568K)
    → Clean & deduplicate (393K)
        → BPE Tokeniser (V = 8,000, trained on 50K subset)
            ├── Trigram LM (Part 2)  ──→ Perplexity: 677.16
            └── LSTM LM (Part 3)    ──→ Perplexity: 105.95
                    └── 2K generated reviews
                            → CNN Discriminator (Part 4) ──→ 91% accuracy
```

---

## Parts Breakdown

### Part 1 — Tokenisation (Bonus): Byte-Pair Encoding
- Custom BPE tokeniser implemented from scratch (no external tokenisation libraries).
- Trained on 50K reviews with 7,950 iterative merges → vocabulary of 8,000 subword tokens.
- Word-level encoding cache provides ~30× speedup for full-corpus tokenisation (11 min 24 s).
- Special tokens: `<PAD>`, `<UNK>`, `<START>`, `<END>`.

### Part 2 — N-Gram Language Model
- Trigram model (N=3) with Laplace (add-k) smoothing.
- Trained on the full corpus: 2.6M unique bigram contexts, 36.2M trigram events.
- Two sampling strategies: greedy decoding and temperature-scaled random sampling.
- Greedy output is empty (model immediately predicts `<END>`); temperature sampling produces fragmented subword sequences.

### Part 3 — Deep Learning Language Model (LSTM)
- Single-layer LSTM (256 units) with 128-d embedding, trained on 3.28M sequence pairs from 50K reviews.
- 5 epochs, ~87 min training time; final validation accuracy 20.7%.
- Generates grammatically coherent, review-like text (greedy loops; temperature sampling semi-coherent).
- Perplexity: **105.95** vs. trigram's **677.16** — an 84.4% reduction.

### Part 4 — Deep Learning Discriminator
- 1D CNN classifier distinguishes real reviews from LSTM-generated ones.
- Balanced dataset: 2K real + 2K generated reviews; 80/20 train/test split.
- **91% test accuracy**, precision 0.90/0.92, recall 0.92/0.90, F1 = 0.91.
- Discussion of GAN-based and reranking-based generative frameworks.

### Part 5 — General Comments (No Code)
- Reflections on LLM usage in study, research, work, and life.
- Failure cases encountered (hallucinated citations, version-incompatible code, overreliance).
- Impact of LLMs on business analytics and the future of teaching.

---

## Setup & Installation

### Prerequisites

- Python 3.9+
- Jupyter Notebook or JupyterLab

### Dataset

Download the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset and place `Reviews.csv` in the project root.

### Running the Notebook

```bash
# Clone the repository
git clone https://github.com/<username>/nlp-text-generation.git
cd nlp-text-generation

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows

# Install dependencies (handled automatically by the notebook, or manually):
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn tqdm nltk

# Launch Jupyter
jupyter notebook project.ipynb
```

> **Note:** The first cell of the notebook auto-installs any missing packages. The full pipeline takes ~2.5 hours to run from scratch. If you have pre-trained models in `saved_models/`, the checkpoint loader cell will skip retraining automatically.

---

## Checkpoint System

The notebook saves all trained artefacts to `saved_models/` after each training step. If the kernel crashes or is restarted, re-running the checkpoint loader cell (near the top) reloads everything without retraining:

| Artefact | File | Format |
|----------|------|--------|
| BPE Tokeniser | `bpe_tokenizer.pkl` | Pickle |
| Tokenised Corpus | `tokenized_corpus.pkl` | Pickle |
| Trigram Model | `trigram_lm.pkl` | Pickle |
| LSTM Model | `lstm_language_model.keras` | Keras native |
| Discriminator | `discriminator.keras` | Keras native |

---

## Memory Optimisation

The full pipeline was designed to run in a single Jupyter session on a standard laptop (~8–16 GB RAM). Key optimisations include:

- **Batched LSTM perplexity** — predictions in mini-batches of 512 to avoid a 12.8 GB allocation that previously caused an OOM kernel kill.
- **Word-level BPE cache** — O(1) lookup for repeated words, reducing full-corpus encoding from hours to ~11 minutes.
- **Strategic `del` + `gc.collect()`** — Python lists, training arrays, and obsolete models are freed immediately after use, reclaiming ~1.3 GB at peak stages.

---

## Technologies

- **Python 3.9** — Core language
- **TensorFlow / Keras** — LSTM language model and CNN discriminator
- **NumPy / Pandas** — Data manipulation
- **Matplotlib / Seaborn** — Visualisation
- **scikit-learn** — Train/test splitting, classification metrics
- **NLTK** — Sentence tokenisation helper
- **LaTeX** — Research report typesetting

---

## Detailed Project Explanation

<details>
<summary><strong>Click to expand full technical documentation</strong></summary>

### 0. Setup and Data Preparation

#### Dependencies

The notebook installs two additional packages on top of the existing environment:

| Package | Purpose |
|---------|---------|
| **TensorFlow** (v2.18.0) | Provides the `tf.keras` API used to build, train, and evaluate the LSTM language model (Part 3) and the CNN discriminator (Part 4). |
| **NLTK** | Lightweight natural-language toolkit; used as a helper for sentence-level operations. |

Other libraries already present (NumPy 1.26.4, Pandas 2.3.3, Matplotlib, Seaborn, scikit-learn, tqdm) are imported at the top of the notebook. A global random seed (`SEED = 42`) is set across Python, NumPy, and TensorFlow to ensure reproducibility.

#### Checkpoint Loader

A dedicated checkpoint-loader cell near the top of the notebook detects previously saved artefacts (BPE tokeniser, tokenised corpus, trigram model, LSTM model, discriminator) in the `saved_models/` directory and reloads them on kernel restart. This allows resuming from any point without retraining, which is critical given that the full pipeline takes over 2 hours end-to-end.

#### Data Loading and Cleaning

The dataset is the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) CSV file (`Reviews.csv`), containing **568,454** rows with columns such as `Id`, `ProductId`, `UserId`, `Score`, `Summary`, and `Text`.

**Cleaning steps applied:**

1. **Drop nulls:** Any row where the `Text` column is missing is removed.
2. **Remove duplicates:** Rows with the same `UserId` and `Text` are deduplicated to avoid inflating counts with copy-pasted reviews.
3. **Text normalisation:** A `clean_text()` function lowercases the text, strips HTML tags (some reviews contain `<br>` tags), removes non-alphanumeric characters (keeping basic punctuation), and collapses whitespace.
4. **Filter short reviews:** Reviews shorter than 10 characters are dropped as they carry little meaningful signal.

After cleaning, the dataset shrinks from **568,454** to **393,606** reviews. All cleaned review texts are stored in a Python list called `corpus`.

#### Exploratory Data Analysis

Two visualisations are produced:

- **Score distribution** (bar chart): Shows the class imbalance — score 5 dominates (~190K reviews), followed by 4 (~80K), then 1 (~52K). This is typical of product review datasets where most buyers are satisfied.
- **Review length distribution** (histogram): Shows that most reviews are 30–100 words long, with a long tail extending to 3,399 words.

| Statistic | Value |
|-----------|-------|
| Total reviews (after cleaning) | 393,606 |
| Mean review length | 79.2 words |
| Median review length | 56 words |
| 25th / 75th percentile | 34 / 97 words |
| Max review length | 3,399 words |

---

### Part 1: Tokenisation (Byte-Pair Encoding)

#### What is BPE?

Byte-Pair Encoding is a **subword tokenisation** algorithm. Instead of treating each word as a single token (which leads to enormous vocabularies and cannot handle unseen words) or each character as a token (which loses semantic meaning), BPE finds a middle ground by iteratively merging the most frequent pairs of adjacent symbols.

#### How our BPE Tokeniser Works

The implementation is a `BPETokenizer` class built entirely from scratch (no external tokenisation libraries). Here is the workflow:

**Training phase (on 50,000 reviews):**

1. **Pre-tokenisation:** Each review is split on whitespace into words. Each word is converted into a tuple of characters with a special end-of-word marker `▁` appended (e.g., `"hello"` becomes `('h', 'e', 'l', 'l', 'o', '▁')`). This marker allows the tokeniser to reconstruct word boundaries during decoding.

2. **Word frequency counting:** We count how often each character-tuple word appears across the training corpus (33,532 reviews/s processing speed).

3. **Initial vocabulary:** The starting vocabulary is the set of all individual characters found in the corpus (50 symbols), plus four special tokens: `<PAD>` (padding), `<UNK>` (unknown), `<START>` (beginning of review), and `<END>` (end of review).

4. **Iterative merging:** In each iteration:
   - Count every adjacent pair of symbols across all words, weighted by word frequency.
   - Find the most frequent pair (e.g., `('t', 'h')` if "th" is very common).
   - Merge that pair into a single new token (`"th"`) and add it to the vocabulary.
   - Update all word representations to reflect the merge.
   - Repeat for **7,950 merges** until the vocabulary reaches the target size of **8,000 tokens**.

5. **Build mappings:** After all merges are complete, a `token2id` dictionary (token string to integer index) and its inverse `id2token` are built.

**Training time:** ~20 minutes (at 6.43 merges/s).

**Encoding phase (converting text to token IDs):**

For each word in the input text, the `_encode_word()` method replays the learned merges in order. For each merge `(a, b)`, it scans the symbol list and replaces adjacent occurrences of `a` followed by `b` with the merged token `ab`. After all merges are applied, the remaining symbols are looked up in `token2id`. If a symbol is not found (extremely rare), it maps to `<UNK>`. The full sentence encoding optionally wraps the token list with `<START>` and `<END>` IDs.

**Word-level encoding cache:** A critical optimisation: each unique word is encoded once and cached in a dictionary. Subsequent occurrences of the same word are resolved via O(1) lookup, avoiding replaying all 7,950 merges. This reduced full-corpus tokenisation from hours to **11 minutes 24 seconds** (574.65 reviews/s) — a ~30× speedup.

**Decoding phase (converting token IDs back to text):**

Token IDs are mapped back to their string representations via `id2token`. Special tokens are stripped, the remaining strings are concatenated, and the `▁` end-of-word markers are replaced with spaces.

#### Why BPE?

| Advantage | Detail |
|-----------|--------|
| **Open vocabulary** | Can tokenise any word, even unseen ones, by decomposing into known subword units. |
| **Compact vocabulary** | ~8,000 subword tokens cover the entire corpus efficiently. A word-level tokeniser would need 100,000+ entries. |
| **Morphological awareness** | Frequent affixes like `-ing`, `-ed`, `un-` emerge naturally as merged tokens. |
| **Language-agnostic** | Purely data-driven; no language-specific rules or dictionaries required. |

| Disadvantage | Detail |
|--------------|--------|
| **Slow training** | O(vocab × merges) complexity; mitigated by training on a 50K subset. |
| **Less interpretable** | Subword tokens like `"ful▁"` are harder for humans to read than whole words. |
| **Frequency-driven, not meaning-driven** | Merge boundaries are determined by co-occurrence counts, not semantic structure. |

#### Output

The tokeniser is trained once and then used to encode the entire corpus of 393,606 reviews into lists of integer IDs. Each review is wrapped with `<START>` and `<END>` tokens. Both the tokeniser and the `tokenized_corpus` are saved to disk (`saved_models/bpe_tokenizer.pkl` and `saved_models/tokenized_corpus.pkl`).

---

### Part 2: N-Gram Language Model

#### What is an N-Gram Model?

An N-gram language model estimates the probability of the next token given the previous N-1 tokens. It is a purely statistical, count-based approach: it counts how often each N-length sequence of tokens appears in the training data and converts those counts into conditional probabilities.

#### Choice of N = 3 (Trigram)

We use **trigrams** (N = 3), meaning the model predicts the next token based on the previous 2 tokens. This choice balances:

- **Context richness** (more than a bigram's single-token context).
- **Sparsity** (far less sparse than a 4-gram, which would have many contexts that appear only once or never).
- **Memory** (trigram tables are large but manageable; 4-gram tables would be enormous with a subword vocabulary).

#### Implementation: `TrigramLM` Class

The model stores two data structures:

1. `trigram_counts[(w1, w2)][w3]` — a nested dictionary counting how many times token `w3` follows the bigram context `(w1, w2)`.
2. `bigram_counts[(w1, w2)]` — the total count of the bigram context (sum over all `w3`).

**Training:** For each tokenised review, a sliding window of size 3 moves across the token list, incrementing the appropriate counts. The model was trained on all **393,606** reviews in ~30 seconds.

| Statistic | Value |
|-----------|-------|
| Reviews processed | 393,606 |
| Unique bigram contexts | 2,615,860 |
| Total trigram events | 36,198,914 |
| Training time | ~30 seconds |

**Probability estimation** uses **Laplace (add-k) smoothing**:

```
P(w3 | w1, w2) = (C(w1, w2, w3) + k) / (C(w1, w2) + k * V)
```

where `V` is the vocabulary size and `k = 1.0`. This ensures every possible trigram has a non-zero probability.

#### Sampling Strategies

**1. Greedy Decoding (Argmax):**
- At each step, select the token with the highest probability.
- Gets stuck in repetitive loops. With BPE sub-word tokens and Laplace smoothing, the model selects `<END>` immediately, producing **empty output**.

**2. Temperature-Scaled Random Sampling:**
- Divide log-probabilities by a temperature parameter `T`, apply softmax, then sample randomly.
- `T < 1` → more deterministic; `T > 1` → more random and creative.
- Produces diverse but fragmented sub-word text.

---

### Part 3: Deep Learning Language Model (Keras LSTM)

#### Architecture

```
Input (30 token IDs) 
  → Embedding (128-d, mask_zero=True)
  → LSTM (256 units, dropout=0.2, recurrent_dropout=0.2)
  → Dense (8,000 outputs, softmax)
```

Total parameters: **3.47M**

#### Training

- **50,000 reviews** → 3,275,439 (input, target) pairs; 90/10 train/val split.
- **5 epochs**, batch size 256, ~87 min total.
- Final: train loss 4.632 / val loss 4.686; train acc 20.1% / val acc 20.7%.

#### Text Generation

| Setting | Output (truncated) |
|---------|--------------------|
| **Greedy** | "the first day i tried the first few weeks and i was very pleased with the purchase. i was very pleased with the purchase. i was very pleased..." |
| **T = 0.8** | "prepared reviews go through the time and have tried to give my decision. i had to be very temptations for the portion..." |
| **T = 1.2** | "thick to a extremely spoiled scoff. innova isn't only even is stuff about an in thinking of more..." |

#### Perplexity Comparison

| Model | Perplexity |
|-------|-----------|
| Trigram (N=3, Laplace k=1) | **677.16** |
| LSTM (1-layer, 256 units) | **105.95** |

**84.4% reduction** — the LSTM's longer context (30 tokens vs. 2) and learned embeddings dramatically outperform the statistical baseline.

---

### Part 4: Deep Learning Discriminator

#### Architecture

```
Input (60 token IDs)
  → Embedding (128-d)
  → Conv1D (128 filters, kernel 5, ReLU)
  → GlobalMaxPooling1D
  → Dense (64, ReLU) → Dropout (0.3)
  → Dense (1, sigmoid)
```

Total parameters: **1.11M**

#### Results

- Dataset: 2K real + 2K generated reviews; 80/20 split (3,200 train / 800 test).
- **Test accuracy: 91%** | Precision: 0.90 / 0.92 | Recall: 0.92 / 0.90 | F1: 0.91.
- Discussion of GAN-based and reranking-based generative frameworks.

---

### Part 5: General Comments on LLMs

- Reflections on LLM usage in study, research, work, and life.
- Failure cases: hallucinated citations, version-incompatible code (`int | None` on Python 3.9), overreliance.
- Impact on business analytics: democratised data access, shifting analyst roles.
- Before vs. after ChatGPT: feedback-loop speed, evaluation over recall.
- Suggestions for future teaching: integrate AI literacy, assess judgement not recall.

---

### Engineering Challenges & Memory Optimisation

| Stage | Optimisation | Savings |
|-------|-------------|---------|
| BPE tokenisation | Word-level encoding cache | ~30× speedup |
| LSTM data prep | `del` lists after NumPy conversion + `gc.collect()` | ~300 MB |
| After LSTM training | Free training/validation arrays | ~500 MB |
| Perplexity evaluation | Batched prediction (512 samples) | ~12.8 GB |
| Before Part 4 | Release trigram model & eval data | ~500 MB |
| Checkpoints | Pickle + Keras `.save()` after each step | Crash resilience |

Peak memory reduced from ~15 GB to under ~1.5 GB.

</details>

---

## License

This project was developed as coursework for the Deep Learning & Generative AI module at Imperial College Business School. All code is original unless otherwise noted.
