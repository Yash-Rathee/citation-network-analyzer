# Embedding Model Selection Decision

- **Corpus Size:** 16 papers
- **Provisional:** True
- **Selected Model:** None (refused)
- **Reason:** insufficient data, run on the full crawl

Selection rule: smallest model whose primary score (mean of link-prediction ROC-AUC, proxy Recall@10, and hand-labeled Recall@10 if filled) is within 1 standard deviation of the best, tie-breaking on throughput. Refuses to declare a winner below 500 papers.
