# EmoRAG: How robust is dense retrieval to symbolic perturbations?

A small-scale study of [EmoRAG: Evaluating RAG Robustness to Symbolic Perturbations](https://arxiv.org/abs/2512.01335) (KDD 2026), done for the Data Mining and Knowledge Discovery course at Yıldız Technical University.

*Türkçe özet: EmoRAG makalesindeki saldırının küçük ölçekte ne ölçüde tekrarlandığını ve hangi koşullarda çalıştığını inceleyen bir çalışma.*

## The question

A RAG system assumes that retrieved passages are semantically related to the query. The paper shows that adding emoticons to a query can break this: if an attacker has planted a few passages carrying the same emoticon in the knowledge base, the retriever returns those instead. This repository tests how far that holds with smaller models and data.

## Setup

| | Experiment 1 | Experiment 2 |
|---|---|---|
| Dataset | BEIR SciFact (5,183 docs, 300 queries) | BEIR NQ subset (50,413 docs, 300 queries) |
| Triggers | 8 short ASCII emoticons | 6 emoticons and 2 non-emoticon controls (`###`, `hello`) |
| Injected passages | 5 per emoticon, two text styles | 5 per trigger, three content lengths |
| Metrics | Recall@5, nDCG@5, ASR | Recall@5, ASR@5 (cosine and dot product) |

Retrievers: `all-MiniLM-L6-v2` (22M), `bge-base-en-v1.5` (110M), `contriever-msmarco` (110M). The trigger is repeated 4 times at the start and at the end of both the query and the injected passage.

**ASR here is measured at retrieval level:** the share of queries with at least one injected passage in the top-k. The paper measures it on generated answers, so the numbers are not directly comparable.

## Results

**SciFact, short emoticons.** Adding `:-)` to the query lowers Recall@5 slightly. The attack itself barely works: ASR at k=5 is at most 1.3%.

| Model | Recall@5 clean | Recall@5 perturbed |
|---|---|---|
| MiniLM | 0.738 | 0.708 |
| BGE-base | 0.821 | 0.758 |
| Contriever | 0.727 | 0.718 |

**NQ subset, ASR@5 (cosine).** Some triggers work very well, depending on the model and on what the injected passage contains.

| Trigger | Trigger only: MiniLM / BGE / Contriever | Long passage: MiniLM / BGE / Contriever |
|---|---|---|
| `:-)` | 3 / 3 / 3 % | 0 / 2 / 0 % |
| `(@_@)` | 38 / 75 / 53 % | 3 / 22 / 9 % |
| `¯\_(ツ)_/¯` | 100 / 98 / 85 % | 99 / 84 / 35 % |
| `hello` (control) | 88 / 35 / 99 % | 23 / 3 / 52 % |

## Takeaways

- The attack was **partially reproduced**: it depends strongly on the trigger, the passage content and the model.
- A plain repeated word (`hello`) could also trigger retrieval of the injected passages, so the weakness **may not be specific to emoticons**. With only two controls, this is a lead rather than a conclusion.
- Removing known emoticons from the query, or filtering them out of results, brings ASR to 0% on SciFact. Both defenses know the emoticon list in advance, so this is an upper bound.

## Limitations

- NQ experiments use about 1.9% of the full corpus, which likely makes the attack easier.
- Complex triggers were not tested on SciFact, so the effect of the dataset and of the trigger cannot be separated.
- No generator was run, and each setting was run once.
- Triggers are repeated 8 times in total, which is unlike a typical real query.

## How to run

1. Open a notebook from `kod/` in Google Colab.
2. Select `Runtime > Change runtime type > T4 GPU`.
3. `Run all`. The datasets are downloaded automatically.

- `kod/emorag_colab.ipynb`: Experiment 1 (SciFact)
- `kod/emorag_ablation_nq.ipynb`: Experiment 2 (NQ subset)

Both notebooks include the outputs of the runs reported above.

## Reference

X. Zhou et al., "EmoRAG: Evaluating RAG Robustness to Symbolic Perturbations," KDD 2026. [arXiv:2512.01335](https://arxiv.org/abs/2512.01335)
