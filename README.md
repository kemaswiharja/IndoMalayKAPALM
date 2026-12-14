# IndoMalayKAPALM: Knowledge Graph-Augmented Fake News Detection for Indonesian and Malay

Code and data for the paper:

> **A Lightweight Adaptation of a Knowledge Graph-Augmented Language Model for Indonesian and Malay Fake News Detection**
> Kemas Rahmat Saleh Wiharja, Warih Maharani, Farrell Habibie, Sutan Rifky Tedjasukmana, Donni Richasdy (Telkom University), Sy. Yuliani Yakub (Universitas Multimedia Nusantara), Raheem Mafas, Nirase Fathima Abubacker (Asia Pacific University of Technology & Innovation, Malaysia).
> *ACM Transactions on Asian and Low-Resource Language Information Processing* (TALLIP), revised manuscript under review.

IndoMalayKAPALM adapts **KAPALM** (Ma et al., Findings of EMNLP 2023) to Indonesian and Malay news. It adds LLM-based entity normalisation, Wikidata linking, centrality-based graph pruning, compact graph attention networks (GATs) and late fusion, so that a knowledge graph (KG)-augmented detector can run on a single consumer GPU.

The code was originally developed by Farrell Habibie ([@Farrellhrs](https://github.com/Farrellhrs)) in [Farrellhrs/knowledge-graph-for-fake-news-detection-](https://github.com/Farrellhrs/knowledge-graph-for-fake-news-detection-). This repository is the paper's main home.

## Repository status

This repository contains the code, data and results of the **originally submitted version** of the paper. That version used a 34,910-article IndoMalayHoax dataset, single-run ablations and a Gemini-based entity normaliser.

The **revised manuscript** (summarised below) extends that work: a larger IndoMalayHoax-56k corpus, every system trained over the same 10 seeds with significance tests, a fully fine-tuned XLM-RoBERTa variant, an entity-link quality audit, wrong-link experiments and a dataset-bias analysis. The code, configuration and per-seed results for the revision are still to be added:

- [ ] IndoMalayHoax-56k dataset and its knowledge graphs
- [ ] Training code for IndoMalayKAPALM + XLM-R (fully fine-tuned) and the matched XLM-R control
- [ ] Significance tests (paired hierarchical bootstrap, McNemar, Welch)
- [ ] Entity-link precision sample with the LLM judge's context
- [ ] Wrong-link (`noise_p50`, `noise_p100`, `filtered`, `legacy`) and three-seed ablation runs
- [ ] Per-seed test predictions for all systems

The numbers in [Results](#results-revised-manuscript) come from the revised manuscript. The result files in `full_scale/`, `few_shot/`, `ablation_study/` and `docs/experiment_log.xlsx` belong to the original submission and are superseded.

## Method

```
News text ──► IndoBERT (BERT for English), last layer trained ────────────► h_text   ∈ R^768 ─┐
                                                                                               │
Entities ──► BERT NER ──► LLM normalisation ──► Wikidata linking (2 hops)                      │
          ──► per-article knowledge graph                                                      ├─► concat ∈ R^1344 ──► 2-layer MLP ──► real / fake
                │                                                                              │
                ├─► keep top-20 nodes by degree ──► 2-layer GAT (8 heads) + interaction node ──► h_coarse ∈ R^384 ─┤
                │                                                                              │
                └─► mentioned entities + first-degree neighbours ──► GAT (4 heads) + attentive pooling ──► h_fine ∈ R^192 ─┘
```

1. **Entity extraction and normalisation.** `cahya/bert-base-indonesian-NER` (Indonesian and Malay) or `dslim/bert-base-NER` (English) finds entity mentions. An LLM expands abbreviations and fixes informal spellings, for example "McD" → "McDonald's" and "DPR" → "Dewan Perwakilan Rakyat".
2. **Knowledge graph retrieval.** Each normalised entity is linked to Wikidata, and its level-1 and level-2 neighbours are retrieved.
3. **Pruning.** The coarse graph keeps the 20 nodes with the highest degree centrality. The fine-grained graph keeps the mentioned entities and their first-degree neighbours.
4. **Graph encoding.** Compact GATs with degree-based node features. The coarse encoder adds a learnable interaction node; the fine encoder uses attentive multi-head pooling.
5. **Text encoding and late fusion.** IndoBERT (`indolem/indobert-base-uncased`) or `bert-base-uncased`, with only the last layer trained. The three representations are concatenated and classified by a two-layer MLP.

In the revised paper, a second variant (**IndoMalayKAPALM + XLM-R**) replaces the partially trainable encoder with a fully fine-tuned XLM-RoBERTa (base).

## Datasets

| Statistic | Politifact | GossipCop | IndoMalayHoax-56k |
|---|---|---|---|
| Real news | 9,392 | 15,842 | 37,125 |
| Fake news | 11,759 | 4,773 | 18,999 |
| Total | 21,151 | 20,615 | 56,124 |
| Indonesian / Malay | – | – | 18,705 / 37,419 |
| Avg. words per item | 21.0 | 11.4 | 303.5 |
| Avg. linked entities per item | 2.23 | 2.07 | 7.76 |
| Items with a non-empty KG | 95.8% | 93.6% | 95.9% |

Statistics after duplicate removal, from the revised manuscript.

**IndoMalayHoax-56k.** The Indonesian articles come from CNN Indonesia, Kompas and Tempo (labelled real) and TurnBackHoax (labelled fake). The Malay articles come from the fake news corpus distributed with the [Malaya](https://github.com/huseinzol05/malaya) toolkit (Zolkepli, 2018).

**Files in this repository (original submission).** `dataset/dataset_indo_malay__filtered_46k_no_dup.csv` holds the earlier 34,910-article IndoMalayHoax (`id`, `fulltext`, `label`). `dataset/politifact_01.csv` and `dataset/gossipcop_01.csv` hold the English benchmarks.

## Results (revised manuscript)

F1 of the fake class (%), mean ± standard deviation over the same 10 seeds. Full-scale setting: 80/10/10 split.

| System | IndoMalayHoax-56k | Politifact | GossipCop |
|---|---|---|---|
| KAPALM (original, re-implemented) | 89.93 ± 0.19 | 75.29 ± 0.70 | 62.98 ± 1.64 |
| Text only (same partially trainable encoder) | 90.16 ± 0.27 | 74.87 ± 0.79 | 61.53 ± 1.54 |
| **IndoMalayKAPALM** | 89.88 ± 0.29 | 75.17 ± 0.72 | 61.83 ± 1.44 |
| XLM-RoBERTa, fully fine-tuned (best baseline for IndoMalayHoax-56k) | 91.85 ± 0.24 | 71.68 ± 0.71 | 69.14 ± 1.27 |
| **IndoMalayKAPALM + XLM-R**, fully fine-tuned | 92.77 ± 0.22 | 75.91 ± 0.72 | 67.60 ± 1.30 |
| XLM-R alone, same recipe (matched control) | 93.10 ± 0.24 | 75.58 ± 0.78 | 68.32 ± 0.77 |

The paper's Table 3 has the full few-shot results (k ∈ {2, 4, 8, 16, 100}) and all four fine-tuned baselines (XLM-RoBERTa, RoBERTa, IndoBERT, DeBERTa-v3).

**Main findings**

- **Pruning costs no accuracy.** IndoMalayKAPALM matches the original KAPALM on all three datasets. No difference is significant.
- **Much lighter.** Coarse graphs are 18–51× smaller and peak training memory is 3.1–4.1× lower (table below).
- **Fully fine-tuned encoder.** IndoMalayKAPALM + XLM-R significantly outperforms all four fully fine-tuned baselines on IndoMalayHoax-56k and Politifact.
- **The knowledge graph adds no significant gain over the encoder alone.** This holds with both encoders, and is explained by the next three points.
- **Entity linking is the bottleneck.** Estimated link precision is 41.1% on IndoMalayHoax-56k (LLM judge, 95% CI 36.1–46.1).
- **Degree-based node features cannot tell entities apart.** Replacing every entity link with a random one does not change accuracy.
- **Labels follow the source.** In the Indonesian part, the label is fully determined by the news source, so the reported scores overestimate content-based detection.

Future work: more precise entity linking for Indonesian and Malay, semantic node features from Wikidata labels and descriptions, and source-held-out evaluation.

### Efficiency

| Dataset | Model | Coarse nodes (mean) | Fine nodes (mean) | Peak GPU memory |
|---|---|---|---|---|
| IndoMalayHoax-56k | KAPALM | 1,028.9 | 103.7 | 3.63 GB |
| IndoMalayHoax-56k | IndoMalayKAPALM | 20.0 | 4.4 | 0.88 GB |
| Politifact | KAPALM | 395.9 | 40.2 | 1.22 GB |
| Politifact | IndoMalayKAPALM | 20.0 | 2.5 | 0.40 GB |
| GossipCop | KAPALM | 364.3 | 33.1 | 1.12 GB |
| GossipCop | IndoMalayKAPALM | 20.0 | 2.8 | 0.27 GB |

Both models have 8.76 M trainable parameters. Fully fine-tuning XLM-RoBERTa inside the model takes about 25 minutes for 4 epochs on a single RTX 3080–3090 class GPU, with 7.0 GB peak memory.

## Repository structure

```
├── dataset/                  # Datasets of the original submission (single copy of each)
│   ├── dataset_indo_malay__filtered_46k_no_dup.csv   # IndoMalayHoax, original version (34,910 rows)
│   ├── politifact_01.csv
│   └── gossipcop_01.csv
├── preprocess/               # Text → entities → Wikidata → per-article KG (.gpickle)
│   ├── graph_pipeline.py         # NER + LLM entity normalisation + Wikidata linking (English)
│   ├── graph_pipeline_indo.py    # Indonesian/Malay variant
│   ├── preprocess_dataset_improved.py / *_indo.py    # Batch runners (multiprocessing)
│   ├── kapalm_model.py
│   └── graph_io_utils.py
├── original_kapalm/          # KAPALM re-implementation (baseline)
│   ├── full_scale/
│   └── few_shot/
├── full_scale/               # IndoMalayKAPALM, 80/10/10 training
│   ├── politifact/  gossipcop/  indomalay/            # scripts + logs + reports
├── few_shot/                 # k ∈ {2,4,8,16,100} protocol
│   ├── politifact/  gossipcop/  indomalay/            # (result_75/ = top-N 75 runs)
├── ablation_study/           # w/o graph pooling & w/o interaction node
│   ├── politifact/  gossipcop/  indomalay/
├── docs/experiment_log.xlsx  # Experiment log of the original submission
└── requirements.txt
```

## Running the pipeline

**1. Build knowledge graphs.** The code in this repository normalises entities with Gemini, so it needs a Gemini API key. The revised paper used GPT-5.6-luna for IndoMalayHoax-56k and Qwen2.5-72B-Instruct (served locally with vLLM) for the English datasets.

```bash
export GEMINI_API_KEY="your-key-here"
cd preprocess
python preprocess_dataset_improved.py          # English datasets
python preprocess_dataset_improved_indo.py     # IndoMalayHoax
```

This extracts entities with BERT NER, normalises them with the LLM, links them to Wikidata (SPARQL + REST API) and builds 2-hop knowledge graphs saved as `processed_graphs_<dataset>/successful/graph_<id>.gpickle`.

**2. Train (full-scale):**

```bash
cd full_scale/indomalay        # or politifact / gossipcop
python kapalm_training_binary_indomalay_fullscale.py
```

**3. Few-shot protocol** (k ∈ {2, 4, 8, 16, 100}):

```bash
cd few_shot/indomalay
python kapalm_training_binary_indomalay_fewshot.py
```

**4. Ablations:**

```bash
cd ablation_study/indomalay
python run_ablation.py
```

Graphs are cached as PyTorch Geometric tensors after the first load (`cache*/`), so later runs are faster.

**Training setup in the revised paper.** AdamW, learning rate 1e-5, linear schedule with 500 warm-up steps, batch size 32, gradient clipping at 1.0, bf16 mixed precision. Full-scale runs take 100 epochs and few-shot runs 50; the checkpoint with the best validation F1 is tested. The 10 seeds are listed in Section 4.1 of the paper.

## Hardware

The revised experiments ran on an Apple MacBook Pro (M5, 24 GB unified memory, PyTorch MPS) and on single NVIDIA RTX 3090 (24 GB) and A40 (48 GB) GPUs. The pruned model trains comfortably within a 16 GB consumer GPU.

## Citation

```bibtex
@article{wiharja2026indomalaykapalm,
  title   = {A Lightweight Adaptation of a Knowledge Graph-Augmented Language Model for Indonesian and Malay Fake News Detection},
  author  = {Wiharja, Kemas Rahmat Saleh and Maharani, Warih and Habibie, Farrell and Tedjasukmana, Sutan Rifky and Richasdy, Donni and Yakub, Sy. Yuliani and Mafas, Raheem and Abubacker, Nirase Fathima},
  journal = {ACM Transactions on Asian and Low-Resource Language Information Processing},
  note    = {Under review},
  year    = {2026}
}
```

Original KAPALM: Jing Ma, Chen Chen, Chunyan Hou and Xiaojie Yuan. 2023. *KAPALM: Knowledge Graph Enhanced Language Models for Fake News Detection.* Findings of EMNLP 2023, 3999–4009.

## Acknowledgments

This research was funded by an internal research grant from Telkom University, number 441/LIT06/PPM-LIT/2024.

## License

The code is released under the [MIT License](LICENSE).

The datasets are derived from third-party sources: CNN Indonesia, Kompas, Tempo, TurnBackHoax, the Malaya corpus, PolitiFact and FakeNewsNet. They are shared for research use only and remain subject to the terms of their original sources; the MIT License does not cover them.
