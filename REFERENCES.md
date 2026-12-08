# Research and model references

[Overview](README.md) · [Report](REPORT.md) · [Experiment guide](EXPERIMENTS.md)

This guide connects the research questions to the published methods and checkpoints. The numerical findings in the report come from the [saved project results](outputs/diagnostics/RESULTS.md). The cited papers do not supply the evaluation labels for this corpus.

## Corpus and pledge definitions

- [Source register](data/sources.csv), [edition notes](data/edition_notes.md) and [archived passages](reference/data/master_passages.csv). The source register identifies the manifesto editions. The accompanying [Indian manifesto sentiment project](https://github.com/Sukrit0210/indian-manifesto-sentiment) produced the passage dataset.
- Manifesto Project. [Coding instructions and handbooks](https://manifesto-project.wzb.eu/information/documents/handbooks). The concept of a quasi-sentence motivates dividing long passages into policy statements. This project uses an automatic approximation and preserves character offsets.
- Robert Thomson et al. (2017). [The Fulfillment of Parties’ Election Pledges: A Comparative Study on the Impact of Power Sharing](https://onlinelibrary.wiley.com/doi/full/10.1111/ajps.12313). *American Journal of Political Science*. Provides political-science context for identifying commitments. Following a promise across texts is a different research question from checking its implementation.
- Tommaso Fornaciari, Dirk Hovy, Elin Naurin, Julia Runeson, Robert Thomson and Pankaj Adhikari (2021). [“We will Reduce Taxes” – Identifying Election Pledges with Language Models](https://aclanthology.org/2021.findings-acl.301/). *Findings of ACL-IJCNLP*. Closely related work on automated pledge identification. This study also asks whether a retrieved earlier commitment has changed. It uses its own [relation codebook](data/review/CODEBOOK.md).

## Weak labels and behavioural evaluation

- Alexander Ratner et al. (2017). [Snorkel: Rapid Training Data Creation with Weak Supervision](https://arxiv.org/abs/1711.10160). Background for rules that label or abstain, and for measuring coverage, overlap and conflict. The repository implements its own rules and detector. It does not fit a Snorkel label model.
- Marco Tulio Ribeiro, Tongshuang Wu, Carlos Guestrin and Sameer Singh (2020). [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/). *ACL*. Motivates separate checks of invariance and responses to meaning changes.
- Matt Gardner et al. (2020). [Evaluating Models’ Local Decision Boundaries via Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/). *Findings of EMNLP*. Motivates small, targeted changes to the same source statement. This project generates controlled variants programmatically.
- William Huang, Haokun Liu and Samuel R. Bowman (2020). [Counterfactually-Augmented SNLI Training Data Does Not Yield Better Generalization Than Unaugmented Data](https://aclanthology.org/2020.insights-1.13/). *Insights from Negative Results in NLP*. Motivates checking whether improvements transfer to other evaluation sets when the number of training examples is held fixed.

## Retrieval and comparison

- Stephen Robertson and Hugo Zaragoza (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). Basis for the lexical retrieval score.
- Gordon V. Cormack, Charles L. A. Clarke and Stefan Büttcher (2009). [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114). *SIGIR*. Combines ranks from lexical and dense search.
- Nils Reimers and Iryna Gurevych (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). *EMNLP-IJCNLP*. Explains why independently encoded texts can support efficient similarity search.
- Wenhui Wang et al. (2020). [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957). Background for the compact Transformer architecture used in retrieval and pair classification.
- Ilya Loshchilov and Frank Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *ICLR*. Describes the AdamW optimizer used for fine-tuning.
- Shaden Shaar et al. (2020). [That is a Known Lie: Detecting Previously Fact-Checked Claims](https://aclanthology.org/2020.acl-main.332/). *ACL*. An adjacent research problem in retrieving earlier formulations of a claim.
- Nandan Thakur et al. (2021). [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663). Context for comparing lexical, dense and reranking methods. The retrieval tests here use only the manifesto corpus.

## Model cards and implementation

| Model | Use in this study |
|---|---|
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Frozen statement vectors for pledge detection, retrieval and the embedding overlap audit. |
| [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Frozen relevance reranker in one retrieval check. In the relation experiments, the script replaces its scoring head and fine-tunes the model for three labels. |
| [ManifestoBERTa, 56 policy categories](https://huggingface.co/manifesto-project/manifestoberta-xlm-roberta-56policy-topics-sentence-2023-1-1) | Frozen policy-topic classification for describing and forecasting pledge shares. |
| [DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) | Frozen entailment baseline for the three relation descriptions. |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Frozen instruction-following baseline with greedy decoding. |

The [model manifest](data/models.json) records revisions and file hashes for the encoder, topic classifier and cross-encoder. The [baseline configuration](outputs/baseline_comparison/models.json) and [baseline code](src/13_compare_baselines.py) record the frozen comparison models and prompts. See [requirements.txt](requirements.txt) and [run_all.py](run_all.py) for software dependencies and the PyTorch installation.
