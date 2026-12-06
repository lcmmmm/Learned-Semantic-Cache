# Learned Semantic Cache for LLM Serving

When can a cache reuse an answer to a similar question? This project compares seven verification methods on Quora Question Pairs (QQP). E1 measures how well each method recognizes duplicate pairs. E2 measures CPU latency per request. E3 simulates a stream of questions and counts how often the cache can correctly reuse an answer.

## Key results

At the threshold selected for 0.90 validation precision, M2 (cross-encoder) correctly served 6.79% of simulated requests from the cache. M3 (retrieve five candidates and rerank) reached 6.99%, while median latency rose from 36.3 to 88.1 ms on the reported single-thread CPU benchmark. The small difference in correct hits is difficult to resolve with the available duplicate labels. M1 (fine-tuned bi-encoder) reached 4.26% at 22.2 ms per request.

The precision target determines the threshold on validation pairs. Precision can change on held-out pairs and again when the cache retrieves candidates. For M2, the same threshold yielded 0.892 precision on test pairs and a cluster-labelled false-hit rate of 27.8% among simulated cache hits.

## Quick start

Run the commands from the repository root. B0 uses exact matching and needs no model checkpoint.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.evaluate b0
.\.venv\Scripts\python.exe -m pytest
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.evaluate b0
python -m pytest
```

The evaluation prints test metrics and writes a figure under `results/figures/`. Later examples use `python` from this virtual environment. In PowerShell, substitute `.\.venv\Scripts\python.exe` for `python` or activate the environment first.

## Data and checkpoints

The repository includes the [raw QQP file](data/raw/questions.csv) and the [processed splits](data/processed/). The supplied CSVs are ready for evaluation.

| Split | Labelled pairs |
|---|---:|
| Train | 325,468 |
| Validation | 40,569 |
| Test | 38,294 |

The split groups connected questions so that the same normalized question cannot appear across splits. Cache correctness uses a separate grouping built from labelled duplicate pairs. To regenerate the three CSVs from the supplied raw file, run `python -m scripts.make_splits` from the repository root. This writes to `data/processed/`. [Original dataset on Kaggle](https://www.kaggle.com/datasets/quora/question-pairs-dataset)

B1–B3 use a pretrained MiniLM encoder and cache embeddings locally on first use. B2 and B3 can be fitted with the commands below. M1 and M2 require trained checkpoints. M3 uses both. See [Train on Colab](#train-on-colab-gpu) to produce them.

## Layout

```
semcache/
  data.py          load QQP, normalize text, union-find group split, duplicate clusters
  encoder.py       frozen MiniLM encoder with an on-disk embedding cache (B1-B3)
  metrics.py       threshold at a precision target, recall, PR-AUC, bootstrap CI   (E1)
  index.py         cache of answered questions with exact top-k search    (E2, E3)
  simulate.py      cache simulation                                                (E3)
  verifiers/
    base.py        Verifier interface: score(q, q') -> higher = more likely duplicate
    baselines.py   B0 exact match, B1 cosine threshold, B2 logistic regression, B3 MLP
    neural.py      M1 fine-tuned bi-encoder, M2 cross-encoder, M3 retrieve-then-rerank
scripts/
  export_hard_negatives.py top validation negatives for manual error analysis
  make_splits.py   write data/processed/{train,val,test}.csv
  pr_diagnostic.py         precision at each recall level, label-noise check
  evaluate.py      E1 for one verifier
  plot_e1.py       E1 figure: precision-recall curves of all verifiers
  latency.py       E2, run locally on CPU
  plot_e2.py       E2 figure
  simulate.py      E3 for one or more verifiers
  e3_errors.py     E3 false hits and misses for manual error analysis
  plot_e3.py       E3 figure
  train_m1.py      GPU training (Colab)
  train_m2.py      GPU training (Colab)
analysis/          labelled E3 error-analysis samples
figures/           figures for the report (results/ is not tracked)
notebooks/
  colab_train.ipynb
tests/
```

## B1: Cosine Threshold

B1 scores a pair by the cosine similarity of frozen
`msmarco-MiniLM-L6-cos-v5` embeddings; it has no trainable parameters.
It shares the embedding cache with B2 (`semcache/encoder.py`).

```bash
python -m scripts.evaluate b1
```

Results: test PR-AUC = 0.725. At target P >= 0.90 (t = 0.9748), test
precision = 0.900 and recall = 8.1% (95% CI 7.6–8.6%). P >= 0.95 and 0.99 are
unreachable: even the 100 most similar validation pairs (cos >= 0.995) have
precision 0.91, so about 9% of near-identical pairs are labelled non-duplicate.

## B2: Logistic Regression

B2 uses 771 symmetric pair features from the frozen
`sentence-transformers/msmarco-MiniLM-L6-cos-v5` encoder,
token-set Jaccard overlap, and token-length difference.
Features are standardized using training-set statistics.
Regularization strength λ is selected by validation PR-AUC.

Train, save, and evaluate:
```bash
python -m scripts.evaluate b2 --save-model checkpoints/b2.joblib
```

Load and evaluate without retraining:
```bash
python -m scripts.evaluate b2 --load-model checkpoints/b2.joblib
```

Results: selected λ = 0.01 (validation PR-AUC 0.757); test PR-AUC = 0.748.
At target P >= 0.90 (t = 0.9348, 181 validation pairs accepted), test
precision = 0.848 and recall = 1.1% (95% CI 0.9–1.3%). P >= 0.95 and 0.99
are unreachable.

Feature-group ablation (`python -m scripts.evaluate b2 --drop-features <groups>`): each
row refits B2 without some groups, with λ again chosen by validation PR-AUC.

| Features | Dimensions | Test PR-AUC | P >= 0.90: test precision / recall |
|---|---|---|---|
| all (B2) | 771 | 0.748 | 0.848 / 1.1% |
| without cos | 770 | 0.748 | 0.856 / 1.1% |
| without \|u − v\| | 387 | 0.737 | unreachable |
| without u ⊙ v | 387 | 0.732 | 0.888 / 12.0% |
| without Jaccard | 770 | 0.748 | 0.853 / 1.1% |
| without length difference | 770 | 0.748 | 0.897 / 0.7% |
| cos, Jaccard, length difference | 3 | 0.726 | 0.893 / 10.2% |
| cos only | 1 | 0.725 | 0.900 / 8.1% |

The two 384-dimensional groups carry B2's gain in PR-AUC: without both, it falls to
0.726, the level of B1. The scalar features add little. The cosine is the sum of
u ⊙ v, so dropping it changes nothing, and dropping Jaccard or the length difference
leaves PR-AUC unchanged. At the high-precision end, u ⊙ v has the opposite effect:
with it, validation precision falls below 0.90 once more than 100–183 pairs are
accepted, so recall stays near 1%; without it, recall at P >= 0.90 is 12.0%, above
B1's 8.1%. Cos alone reproduces B1 exactly (logistic regression on one feature is
monotone in it), which checks the pipeline.

## B3: MLP

B3 uses the same pair features and training-set standardization as B2,
followed by an MLP with two ReLU hidden layers (256 and 64 units) and dropout 0.2.
It is trained with binary cross-entropy and Adam (learning rate 1e-3,
weight decay 1e-5, batch size 512). Training stops when validation PR-AUC has not
improved for 3 epochs, and the weights of the best epoch are restored (the same
criterion that selects λ for B2).

```bash
python -m scripts.evaluate b3 --save-model checkpoints/b3.pt   # fit and evaluate
python -m scripts.evaluate b3 --load-model checkpoints/b3.pt   # evaluate a saved model
```

Results: validation PR-AUC is highest at epoch 2 (0.810); training stops after
epoch 5. Test PR-AUC = 0.781. At target P >= 0.90 (t = 0.8404), test
precision = 0.880 and recall = 17.9% (95% CI 17.2–18.5%). At target P >= 0.95
(t = 0.9509), validation precision is 0.951 on 466 accepted pairs, but test
precision is 0.893 (recall 1.5%). P >= 0.99 is unreachable. Evaluating the
saved model reproduces these numbers exactly.

## M1: Fine-Tuned Bi-Encoder

M1 fine-tunes B1's encoder (`msmarco-MiniLM-L6-cos-v5`, mean pooling, unit norm) with
InfoNCE, Eq. (3) of the proposal, and keeps B1's rule: s(q, q') is the cosine of the two
embeddings. A training example is a duplicate pair (q_i, q_i') from train.csv, with either
question as the anchor. For anchor q_i, the candidates are the positives q_j' of the batch
and up to 5 hard negatives H_i, the labelled non-duplicates of q_i (resampled every epoch;
pairs whose questions share a cluster are skipped). In-batch positives from q_i's cluster
are masked out, so no duplicate is pushed away. It is trained on Colab
(`scripts/train_m1.py`) with τ = 0.05, AdamW (lr 2e-5, 10% warm-up, then linear decay),
batch 64, fp16, and questions truncated to 128 tokens (13 of 431,670 training questions
are longer). After every epoch the validation PR-AUC of the cosine score is measured; the
best epoch is kept, and training stops after 1 epoch without a gain.

```bash
python -m scripts.train_m1 --out checkpoints/m1      # on a GPU; see notebooks/colab_train.ipynb
python -m scripts.train_m1 --max-hard 0 --out checkpoints/m1_nohard   # ablation
python -m scripts.evaluate m1                        # loads checkpoints/m1
python -m scripts.evaluate m1 --load-model checkpoints/m1_nohard
```

The checkpoint is rebuilt from its parts (BERT, mean pooling, normalization), so a folder
saved by the newer sentence-transformers on Colab also loads in an older local install.
Its embeddings are cached under a hash of the weights, so a model retrained into the same
folder never reuses stale embeddings.

Results: validation PR-AUC rises from 0.718 (base encoder) to 0.762 at epoch 1 and falls
to 0.757 at epoch 2, so epoch 1 is kept (about 2 min per epoch on a T4). Test
PR-AUC = 0.768. At target P >= 0.90 (t = 0.9536), test precision = 0.900 and
recall = 17.4% (95% CI 16.7–18.0%). At target P >= 0.95 (t = 0.9930), validation
precision is 0.951 on 329 accepted pairs, but test precision is 0.914 (recall 2.4%,
95% CI 2.2–2.6%). P >= 0.99 is unreachable.

Ablation without hard negatives (`--max-hard 0`, in-batch negatives only): validation
PR-AUC barely moves (0.7177 to 0.7184 at epoch 1). Test PR-AUC = 0.733; at target
P >= 0.90, test precision = 0.903 and recall = 8.8% (95% CI 8.3–9.2%), close to B1;
P >= 0.95 is unreachable. The gain of M1 over B1 thus comes from the hard negatives,
although only 18.5% of the questions in duplicate pairs have any. A likely reason is that
random in-batch negatives are easy for an encoder already trained contrastively on MS MARCO.

## M2: Cross-Encoder

M2 reads the concatenated pair `[CLS] q [SEP] q' [SEP]` with the leakage-free
`msmarco-MiniLM-L6-cos-v5` backbone and a single-logit head on BERT's pooled `[CLS]`
vector, p = sigmoid(w^T tanh(W_p h_[CLS] + b_p) + b). This is how
`AutoModelForSequenceClassification` builds the model: the pooler (W_p, b_p) comes
pretrained with the backbone and is fine-tuned, only w and b are new, and dropout (0.1)
is applied before w during training. It is trained on Colab (`scripts/train_m2.py`) with binary
cross-entropy on 100,000 stratified training pairs, each in both orders (AdamW, lr 2e-5,
10% warm-up, batch 32, fp16, at most 5 epochs). The saved epoch is the one with the
highest validation PR-AUC, and training stops when it has not improved for 1 epoch; the
score is averaged over both input orders, so s(q, q') = s(q', q).

```bash
python -m scripts.train_m2 --out checkpoints/m2   # on a GPU; see notebooks/colab_train.ipynb
python -m scripts.evaluate m2                     # loads checkpoints/m2 (≈15 min on CPU)
```

Results: validation PR-AUC is 0.853, 0.866 and 0.858 after epochs 1–3 (validation loss
0.356, 0.355, 0.405), so epoch 2 is kept and training stops after epoch 3 (about 13 min
on a T4); here both criteria pick the same epoch. Test PR-AUC = 0.838. At target
P >= 0.90 (t = 0.8681), test precision = 0.892 and recall = 42.1% (95% CI 41.3–42.9%).
At target P >= 0.95 (t = 0.9638, 2,045 validation pairs accepted), test precision = 0.924
and recall = 9.0% (95% CI 8.5–9.5%). P >= 0.99 is unreachable.

The first M2 run chose the epoch by validation loss with at most 3 epochs; it kept
epoch 1 (validation PR-AUC 0.856, although epoch 2 reached 0.867 at a higher loss) and
gave test PR-AUC 0.824 and recall 38.1% at P >= 0.90. It is reproduced with
`--select loss --epochs 3`. All verifiers now choose checkpoints by validation PR-AUC,
since every E1 metric depends only on how the scores rank the pairs.

## E1 summary (test split)

B0 uses a fixed normalized-text equality rule. It matched 14 test pairs, of which 10 were labelled duplicates. M3 scores an individual pair with M2 and therefore shares its E1 result. Its retrieval stage is evaluated in E2 and E3. PR-AUC here is average precision.

Thresholds are chosen on validation; "unreachable" means no validation threshold
that accepts at least 50 pairs reaches the target.

| Verifier | PR-AUC | P >= 0.90: precision / recall | P >= 0.95: precision / recall | P >= 0.99 |
|---|---|---|---|---|
| B1 cosine | 0.725 | 0.900 / 8.1% | unreachable | unreachable |
| B2 logistic regression | 0.748 | 0.848 / 1.1% | unreachable | unreachable |
| B3 MLP | 0.781 | 0.880 / 17.9% | 0.893 / 1.5% | unreachable |
| M1 fine-tuned bi-encoder | 0.768 | 0.900 / 17.4% | 0.914 / 2.4% | unreachable |
| M2 cross-encoder | 0.838 | 0.892 / 42.1% | 0.924 / 9.0% | unreachable |

B2 has a higher PR-AUC than B1 but a much lower recall at P >= 0.90: its gain lies
in the lower-precision region of the curve, not among its most confident pairs
(without the u ⊙ v features, its recall at P >= 0.90 rises to 12.0%; see the B2 ablation).
M1 and B3 reach a similar recall at P >= 0.90, but only M1 keeps the target precision
on test (0.900 against 0.880).

```bash
python -m scripts.plot_e1      # figure: figures/e1_pr.png (scores cached in results/e1_scores/)
```

## Evaluation outputs

Each `evaluate` run also saves a figure (PR curves, precision and recall against the
threshold, and a table of every operating point) to `results/figures/`, named like
`e1_b1_prauc0.725_p90-r0.081_p95-na_p99-na_<timestamp>.png`; use `--fig-dir` to change the folder.

E1 reports recall at precision targets 0.90, 0.95 and 0.99. A validation threshold
must accept at least 50 pairs (`--min-accepted`); otherwise the target is reported
as unreachable.

## E2: Latency

`scripts/latency.py` times one request at a time (batch size 1) on the CPU, split into
encoding, exact FAISS search (`IndexFlatIP`) over the cached training questions, and
scoring. Requests are distinct test questions, never in the cache. Each verifier is
first warmed up with 100 requests (`--warmup`, default 100; all reported numbers use it);
then the verifiers are timed in interleaved rounds, in rotating order, so that 200
queries are timed 3 times each per verifier, and medians and 90th percentiles are
appended to `results/latency.csv` with the thread count, cache size, CPU and library
versions. M2 alone retrieves the top 1 with the frozen encoder; M3 retrieves the top k
(default 5) with M1 and lets M2 rescore them (`RetrieveRerank.answer()`); without an M1
or M2 checkpoint it is skipped.

```bash
python -m scripts.latency                          # all verifiers with a checkpoint, 1 thread
python -m scripts.latency --threads 4              # four threads
python -m scripts.latency b1 m1 m2 m3 --cache-sizes 10000 100000 0   # cache sizes, interleaved
python -m scripts.plot_e2                          # figure: results/figures/e2_latency.png
```

Results, measured on one laptop CPU (AMD Zen 5, 16 logical cores; torch 2.14.1+cpu,
faiss 1.15.1) on 2026-12-03, plugged in, best-performance power mode, other programs
closed. Early runs drifted by up to 1.7x between runs (CPU frequency), so all verifiers
are timed interleaved in one session, with the final checkpoints (M2 chosen by
validation PR-AUC; M3 is `RetrieveRerank.answer()`, M1 top 5 rescored by M2). Repeated
runs agree to within 2%.

Median ms per request, 1 thread, cache of all 431,670 training questions (median of 3
runs; range of the total in brackets):

| Verifier | encode | search | score | total | p90 | vs. B1 |
|---|---|---|---|---|---|---|
| B0 exact match | <0.01 | <0.01 | – | <0.01 | <0.01 | – |
| B1 cosine | 7.9 | 13.4 | 0.00 | 21.4 (21.3–21.7) | 24.3 | 1.00x |
| B2 logistic regression | 7.9 | 13.4 | 0.58 | 22.0 (21.9–22.3) | 24.7 | 1.03x |
| B3 MLP | 7.8 | 13.4 | 0.73 | 21.9 (21.8–22.1) | 24.4 | 1.02x |
| M1 fine-tuned bi-encoder | 7.9 | 14.2 | 0.00 | 22.2 (22.1–22.2) | 24.7 | 1.04x |
| M2 cross-encoder | 7.6 | 13.5 | 15.0 | 36.3 (36.2–36.7) | 47.1 | 1.70x |
| M3 retrieve-then-rerank, k = 5 | 7.9 | 14.2 | 66.0 | 88.1 (87.9–88.2) | 134.6 | 4.12x |

B2, B3 and M1 cost the same as B1 to within 1 ms: the features and classifiers take
under 1 ms, and M1 is B1's encoder with fine-tuned weights. M1 doubles B1's
saved-call rate in E3 (4.3% against 2.2% at P >= 0.90) at no extra latency. M2 costs
1.7x B1 for 5.2x its E1 recall at P >= 0.90 (42.1% against 8.1%) and 3.2x its E3
saved-call rate. M3 scores 10 sequences (k = 5 candidates, both orders) instead of
M2's 2, so its scoring takes 4.4x as long and the request 2.4x as long as M2's, for a
saved-call rate of 6.99% against 6.79%, a difference that E3 cannot separate from
label noise. For 2.4x the latency of M2, M3 buys no measurable gain.

Exact search grows linearly with the cache (about 0.32 ms per 10,000 questions), so
verification is a smaller share of the total in a large cache (1 thread, one run with
all sizes interleaved; total ms, search in brackets):

| Cache size | B1 | M1 | M2 | M3, k = 5 | M2 / B1 | M3 / B1 |
|---|---|---|---|---|---|---|
| 10,000 | 7.8 (0.36) | 7.8 (0.35) | 23.4 (0.37) | 82.1 (0.39) | 3.0x | 10.5x |
| 100,000 | 11.1 (3.2) | 11.1 (3.3) | 25.9 (3.2) | 77.7 (3.2) | 2.3x | 7.0x |
| 431,670 | 22.0 (13.8) | 22.1 (14.1) | 36.4 (13.7) | 87.9 (14.0) | 1.7x | 4.0x |

M3's scoring varies by several ms within one run (82.1 ms at 10,000 against 77.7 ms at
100,000, although the search differs by under 3 ms), so its ratios at the smaller sizes
are rough.

With 4 threads, B1 is 6% faster (20.1 ms), M1 9% (20.2 ms), M2 17% (30.1 ms) and M3 38%
(54.6 ms): FAISS parallelizes across queries, so one query's search does not speed up
(13.7 ms), and one short sentence leaves little work to split; the larger cross-encoder
batch of M3 gains the most.

`python -m scripts.plot_e2` draws `results/figures/e2_latency.png`: E1 recall
and E3 saved-call rate at P >= 0.90 against latency, and latency by stage and cache size.

## E3: Cache Simulation

The 51,861 distinct test questions (43,432 duplicate clusters) arrive in a random order
(seed 0) at a cache that starts empty. For each request the verifier picks a cached
question and scores it: B1, B2, B3 and M2 take the nearest cached question by the frozen
encoder, M1 by its own encoder, and M3 lets M2 rescore the top k by M1. The request is a
hit if the score reaches the threshold that E1 chooses on validation for the target
precision; B0 hits only on identical normalized text. A hit is correct if both questions
share a duplicate cluster. The simulation counts each miss as an LLM call and adds the question to the cache. The
saved-call rate is the fraction of requests served by a correct hit; an oracle that
reuses an answer whenever an equivalent question came earlier reaches 16.3%. The
correctness rule is conservative: equivalent questions that no labelled pair links count
as false hits.

```bash
python -m scripts.simulate b0 b1 b2 b3 m1        # CPU, under a minute per run
python -m scripts.simulate m2 m3 --k 1 5 10      # GPU: notebooks/colab_train.ipynb, section 6
python -m scripts.e3_errors results/e3/m3_k5_p0.9_seed0.csv --k 5   # error analysis samples
python -m scripts.plot_e3                        # figure: figures/e3_cache.png
```

Results (%, hit rate / false-hit rate / saved-call rate; oracle saved-call rate 16.3%):

| Verifier | P >= 0.90 | P >= 0.95 |
|---|---|---|
| B0 exact match | 0.08 / 0.0 / 0.08 (no threshold) | – |
| B1 cosine | 2.60 / 17.0 / 2.15 | unreachable |
| B2 logistic regression | 0.37 / 28.8 / 0.26 | unreachable |
| B3 MLP | 4.96 / 25.8 / 3.68 | 0.43 / 31.5 / 0.29 |
| M1 fine-tuned bi-encoder | 5.31 / 19.7 / 4.26 | 0.82 / 13.9 / 0.70 |
| M2 cross-encoder | 9.40 / 27.8 / 6.79 | 1.99 / 25.9 / 1.47 |
| M3, k = 1 | 9.78 / 29.3 / 6.91 | 2.09 / 28.1 / 1.50 |
| M3, k = 5 | 10.58 / 33.9 / 6.99 | 2.28 / 32.3 / 1.54 |
| M3, k = 10 | 10.68 / 34.8 / 6.97 | 2.29 / 32.6 / 1.54 |

The ranking follows E1. At P >= 0.90, M2 saves 6.8% of the LLM calls, 1.6x M1 and 3.2x
B1, while B2 saves almost none. Every verifier stays far below the oracle; the best,
M3 with k = 5, reaches 43% of it. For the learned and cosine-based verifiers, observed false-hit rates exceed the nominal error budgets corresponding to their reachable validation targets, and for M2 the stricter target barely lowers them (27.8% to 25.9%).

The saved-call rate grows as the cache fills (`figures/e3_cache.png`, right). Over the
last quarter of the stream, M2 saves 10.8% of the calls and the oracle 25.0%, against
6.8% and 16.3% over the whole stream. The share of the oracle changes little (M2: 42%
over the whole stream, 43% over the last quarter), so the absolute rates depend on the
length of the stream, but the share of the oracle hardly does.

Retrieval is not the bottleneck. Raising k from 1 to 5 adds 413 hits, of which 40 are
correct, and k = 10 adds no correct hits. For M3 with k = 5 at P >= 0.90, an equivalent
question was in the cache for 4,121 of the misses, and for 4,029 of them (97.8%) it was
among the M1 top 5, so M2 rejected it. More candidates only give the maximum of k M2
scores more chances to cross a threshold that was set for single pairs. Of the 1,860
false hits, 1,557 (83.7%) occurred when no equivalent question was in the cache.

Manual review. We sampled 100 false hits and 100 misses at random from M3 with k = 5 at
P >= 0.90 and labelled whether the two questions ask the same thing
(`analysis/e3_*_m3_k5_p0.9.csv`). In 58 of the false hits they do (33 do not, 9 are
unclear): the clusters miss many duplicates, so every false-hit rate above is an upper
bound. Scaled to all 1,860 false hits, the false-hit rate of this run is about 11–14%
rather than 33.9% (95% CI 8–18%), and its saved-call rate about 9.1–9.4% rather than
7.0%. The oracle is understated for the same reason. In 78 of the misses the cached
question is equivalent (8 are cluster errors, 14 unclear). All but one are verifier
misses, and M2 scores these 78 pairs at a median of 0.74, below t = 0.87. The
validation labels miss duplicates too, so E1 underestimates precision and chooses
conservative thresholds; the threshold, not retrieval, limits the saved calls.

Only differences larger than this noise are conclusions. A verifier's measured
saved-call rate is roughly a lower bound on its true one and its hit rate an upper
bound, so M2 and M3 save more calls than M1, and B3 more than B1, whatever the missing
labels; M1 against B3 and M3 against M2 stay open. Likewise, M1's lower false-hit rate
may only mean that it reuses fewer unlabelled duplicates.

## Train on Colab (GPU)

Open [the training notebook](notebooks/colab_train.ipynb) in Google Colab and select a GPU runtime.

1. Mount Google Drive using section 1. For the supplied split files, keep the cloned repository’s `data/processed/` and skip the split-building cell. To rebuild them in section 3, put `questions.csv` in `MyDrive/semcache/data/raw/` first.
2. In section 2, set `REPO` to `github.com/lcmmmm/Learned-Semantic-Cache.git` and `BRANCH` to `main`. The supplied cell points to the original repository and requests a token. For a public repository, replace the token lookup and clone command with `!git clone -b {BRANCH} https://{REPO} /content/repo`. Keep the subsequent directory change and dependency installation. For a private repository, configure the notebook’s `GITHUB_TOKEN` secret.
3. Train M1 and M2 in section 4. For local evaluation, copy the resulting Drive checkpoint directories into `checkpoints/m1/` and `checkpoints/m2/` at the repository root.
4. To run the GPU cache simulation, use section 6 with the same `main` checkout and both trained checkpoints.
