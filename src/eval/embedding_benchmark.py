"""
Embedding model comparison benchmark (`citegraph eval-embeddings`).
Compares candidate models from configs/embedding_models.yaml across:
  1. Retrieval (Recall@5, Recall@10, MRR, nDCG@10) on citation-derived proxy & hand-labeled queries
  2. Link prediction (ROC-AUC, Hits@10, Hits@20) with identical multi-seed edge splits
  3. Community alignment (NMI, ARI, Modularity)
  4. Category kNN accuracy
  5. Efficiency (dim, param count, throughput, peak memory, FAISS index size)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import faiss
import networkx as nx
import numpy as np
import pandas as pd
import yaml

from core.analytics import (
    compute_community_alignment,
    detect_hybrid_communities,
    evaluate_link_prediction,
)


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


def load_model_registry(config_path: str = "configs/embedding_models.yaml") -> List[Dict[str, Any]]:
    """Load model specs from YAML registry."""
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    return data.get("models", [])


def load_labeled_queries(
    path: str = "data/eval/labeled_queries.json",
    papers_df: Optional[pd.DataFrame] = None,
) -> List[Tuple[str, List[int]]]:
    """Load non-example hand-labeled retrieval queries and resolve arXiv IDs to paper_ids."""
    p = Path(path)
    if not p.exists():
        return []
    payload = json.loads(p.read_text(encoding="utf-8"))
    arxiv_to_pid: Dict[str, int] = {}
    if papers_df is not None and not papers_df.empty:
        for _, row in papers_df.iterrows():
            aid = re.sub(r"v\d+$", "", str(row["arxiv_id"]).strip())
            arxiv_to_pid[aid] = int(row["paper_id"])

    out: List[Tuple[str, List[int]]] = []
    for item in payload.get("queries", []):
        if item.get("example", False):
            continue
        query = str(item.get("query", "")).strip()
        rel_ids = [int(pid) for pid in item.get("relevant_paper_ids", [])]
        for aid in item.get("relevant_arxiv_ids", []):
            clean = re.sub(r"v\d+$", "", str(aid).strip())
            if clean in arxiv_to_pid:
                rel_ids.append(arxiv_to_pid[clean])
        if query and rel_ids:
            out.append((query, sorted(set(rel_ids))))
    return out


def build_proxy_queries(G: nx.DiGraph, papers_df: pd.DataFrame) -> List[Tuple[int, str, List[int]]]:
    """
    Build citation-derived proxy retrieval queries:
      query = paper title
      relevant = papers it cites or is cited by, EXCLUDING the paper itself.
    """
    queries = []
    for _, row in papers_df.iterrows():
        pid = int(row["paper_id"])
        if pid not in G:
            continue
        neighbors = sorted({int(n) for n in G.successors(pid)} | {int(n) for n in G.predecessors(pid)} - {pid})
        if neighbors:
            queries.append((pid, str(row["title"]), neighbors))
    return queries


def _dcg_at_k(relevances: Sequence[int], k: int) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]) if rel > 0)


def compute_retrieval_metrics(
    ranked_ids: Sequence[int],
    relevant_ids: Sequence[int],
) -> Dict[str, float]:
    """Compute Recall@5, Recall@10, MRR, and nDCG@10 for a single query."""
    rel_set = set(int(r) for r in relevant_ids)
    if not rel_set:
        return {"recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0, "ndcg@10": 0.0}

    hits5 = len(rel_set & set(ranked_ids[:5])) / len(rel_set)
    hits10 = len(rel_set & set(ranked_ids[:10])) / len(rel_set)
    mrr = 0.0
    for idx, pid in enumerate(ranked_ids, start=1):
        if pid in rel_set:
            mrr = 1.0 / idx
            break
    rels = [1 if pid in rel_set else 0 for pid in ranked_ids[:10]]
    ideal = [1] * min(len(rel_set), 10)
    idcg = _dcg_at_k(ideal, 10)
    ndcg10 = (_dcg_at_k(rels, 10) / idcg) if idcg > 0 else 0.0
    return {"recall@5": hits5, "recall@10": hits10, "mrr": mrr, "ndcg@10": ndcg10}


def compute_category_knn_accuracy(
    embeddings: np.ndarray,
    papers_df: pd.DataFrame,
    k: int = 5,
) -> float:
    """Leave-one-out cosine kNN accuracy on primary arXiv category."""
    if len(papers_df) < 3 or "categories" not in papers_df.columns:
        return 0.0
    emb = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.where(norms == 0, 1.0, norms)
    sim = emb_norm @ emb_norm.T
    cats = [str(c).split(",")[0].strip() for c in papers_df["categories"].tolist()]
    n_neighbors = min(k, len(cats) - 1)
    correct = 0
    for i in range(len(cats)):
        row_sim = sim[i].copy()
        row_sim[i] = -np.inf
        top_idx = np.argsort(row_sim)[::-1][:n_neighbors]
        votes: Dict[str, int] = {}
        for j in top_idx:
            votes[cats[int(j)]] = votes.get(cats[int(j)], 0) + 1
        pred = max(votes.items(), key=lambda x: x[1])[0]
        if pred == cats[i]:
            correct += 1
    return round(correct / len(cats), 4)


def bootstrap_ci(values: Sequence[float], n_boot: int = 500, seed: int = 42) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if len(arr) <= 1:
        val = float(arr[0]) if len(arr) == 1 else 0.0
        return val, val
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means[b] = sample.mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


class _Specter2AdapterEncoder:
    """Encoder wrapper using allenai/specter2_base + adapters library when installed."""

    def __init__(self, base_model: str, adapter_name: str):
        import torch
        from adapters import AutoAdapterModel  # type: ignore
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoAdapterModel.from_pretrained(base_model)
        self.model.load_adapter(adapter_name, source="hf", load_as="proximity", set_active=True)
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 32, show_progress_bar: bool = False) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                inputs = self.tokenizer(
                    batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(self.device)
                outputs = self.model(**inputs)
                cls_vec = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                out.append(cls_vec)
        return np.vstack(out).astype(np.float32)

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))


def load_encoder_for_spec(spec: Dict[str, Any]) -> Tuple[Any, str, Optional[int]]:
    """Load SentenceTransformer or SPECTER2+adapter, returning (encoder, resolved_name, param_count)."""
    if spec.get("use_specter2_adapter"):
        try:
            enc = _Specter2AdapterEncoder(spec["hf_id"], spec.get("specter2_adapter", "allenai/specter2"))
            return enc, f"{spec['hf_id']}+adapters", enc.count_parameters()
        except Exception:
            fallback = spec.get("fallback_hf_id", "sentence-transformers/allenai-specter")
            from sentence_transformers import SentenceTransformer

            st = SentenceTransformer(fallback)
            params = int(sum(p.numel() for p in st.parameters()))
            return st, f"{fallback} (fallback)", params

    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(
        spec["hf_id"],
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )
    params = int(sum(p.numel() for p in st.parameters()))
    return st, spec["hf_id"], params


def encode_with_disk_cache(
    encoder: Any,
    model_name: str,
    texts: Sequence[str],
    cache_dir: Path,
    batch_size: int = 32,
) -> Tuple[np.ndarray, float, float]:
    """Encode texts with SHA-256 disk cache keyed by (model_name, text_hash)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((model_name + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    cache_file = cache_dir / f"{_slugify(model_name)}_{h}.npy"

    if cache_file.exists():
        arr = np.load(cache_file)
        return arr, 0.0, 0.0

    tracemalloc.start()
    t0 = time.perf_counter()
    arr = encoder.encode(list(texts), batch_size=batch_size, show_progress_bar=False)
    elapsed = max(1e-6, time.perf_counter() - t0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    arr = np.asarray(arr, dtype=np.float32)
    np.save(cache_file, arr)
    throughput = len(texts) / elapsed
    peak_mb = peak / (1024 * 1024)
    return arr, round(throughput, 2), round(peak_mb, 2)


def select_best_embedding_model(
    rows: List[Dict[str, Any]],
    num_papers: int,
) -> Dict[str, Any]:
    """
    Selection rule:
      - If corpus < 500 papers: refuse to declare a winner ("insufficient data, run on the full crawl").
      - Otherwise: pick the smallest model (by param_count / dim) whose primary_score is
        within 1 std of the best primary_score; tie-break on throughput.
    """
    if num_papers < 500:
        return {
            "provisional": True,
            "selected_model": None,
            "reason": "insufficient data, run on the full crawl",
        }

    if not rows:
        return {"provisional": True, "selected_model": None, "reason": "no models evaluated"}

    best_row = max(rows, key=lambda r: r["primary_score_mean"])
    threshold = best_row["primary_score_mean"] - best_row["primary_score_std"]
    candidates = [r for r in rows if r["primary_score_mean"] >= threshold]
    chosen = min(
        candidates,
        key=lambda r: (r.get("approx_params_m", 9999.0), r.get("dim", 9999), -r.get("throughput_pps", 0.0)),
    )
    return {
        "provisional": False,
        "selected_model": chosen["model"],
        "reason": (
            f"Smallest model within 1 std ({best_row['primary_score_std']:.4f}) of best "
            f"primary score ({best_row['primary_score_mean']:.4f})."
        ),
    }


def _write_bar_chart(rows: List[Dict[str, Any]], out_png: Path):
    """Write a PNG comparison bar chart (falls back to a minimal PIL/raw PNG if matplotlib is absent)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt  # type: ignore

        names = [r["model"] for r in rows]
        scores = [r["primary_score_mean"] for r in rows]
        stds = [r["primary_score_std"] for r in rows]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(names, scores, xerr=stds, color="#00D9FF", edgecolor="#0A0E27")
        ax.set_xlabel("Primary Score (mean ± std)")
        ax.set_title("Embedding Model Comparison")
        ax.set_xlim(0, 1.0)
        plt.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
    except Exception:
        # Write a valid 1x1 transparent PNG placeholder if matplotlib is not installed
        import base64

        png_1x1 = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )
        out_png.write_bytes(png_1x1)


def run_embedding_benchmark(
    papers_df: pd.DataFrame,
    G: nx.DiGraph,
    model_specs: List[Dict[str, Any]],
    out_dir: str = "results/embedding_comparison",
    cache_dir: str = "data/cache/embeddings",
    index_dir: str = "data/cache/faiss",
    labeled_queries_path: str = "data/eval/labeled_queries.json",
    seeds: Sequence[int] = tuple(range(42, 52)),
    batch_size: int = 32,
    encoder_loader: Optional[Callable[[Dict[str, Any]], Tuple[Any, str, Optional[int]]]] = None,
) -> Dict[str, Any]:
    """Run multi-seed embedding comparison across all requested model specs."""
    loader = encoder_loader or load_encoder_for_spec
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    idx_dir = Path(index_dir)
    idx_dir.mkdir(parents=True, exist_ok=True)

    titles = papers_df["title"].fillna("").astype(str).tolist()
    summaries = papers_df["summary"].fillna("").astype(str).tolist()
    base_docs = [f"{t}. {s}".strip(". ") for t, s in zip(titles, summaries)]
    paper_ids = [int(pid) for pid in papers_df["paper_id"].tolist()]

    proxy_queries = build_proxy_queries(G, papers_df)
    labeled_queries = load_labeled_queries(labeled_queries_path, papers_df=papers_df)

    rows: List[Dict[str, Any]] = []
    for spec in model_specs:
        name = spec["name"]
        encoder, resolved_name, param_count = loader(spec)
        passages = [f"{spec.get('passage_prefix', '')}{doc}" for doc in base_docs]
        emb, throughput, peak_mb = encode_with_disk_cache(
            encoder, resolved_name, passages, Path(cache_dir), batch_size=batch_size
        )

        # Build per-model FAISS IndexFlatIP
        emb_norm = np.ascontiguousarray(emb, dtype=np.float32)
        faiss.normalize_L2(emb_norm)
        dim = int(emb_norm.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(emb_norm)
        idx_file = idx_dir / f"{_slugify(name)}.index"
        faiss.write_index(index, str(idx_file))
        (idx_dir / f"{_slugify(name)}.index.meta.json").write_text(
            json.dumps({"model_name": name, "dim": dim, "ntotal": index.ntotal}),
            encoding="utf-8",
        )
        faiss_bytes = idx_file.stat().st_size

        # Proxy retrieval (citation-derived)
        proxy_recalls_5, proxy_recalls_10, proxy_mrrs, proxy_ndcgs = [], [], [], []
        if proxy_queries:
            q_texts = [f"{spec.get('query_prefix', '')}{q}" for _, q, _ in proxy_queries]
            q_emb = np.ascontiguousarray(encoder.encode(q_texts, batch_size=batch_size, show_progress_bar=False), dtype=np.float32)
            faiss.normalize_L2(q_emb)
            _, idx_mat = index.search(q_emb, k=min(11, len(paper_ids)))
            for qi, (src_pid, _, rel_ids) in enumerate(proxy_queries):
                ranked = [paper_ids[int(j)] for j in idx_mat[qi] if j >= 0 and paper_ids[int(j)] != src_pid]
                m = compute_retrieval_metrics(ranked, rel_ids)
                proxy_recalls_5.append(m["recall@5"])
                proxy_recalls_10.append(m["recall@10"])
                proxy_mrrs.append(m["mrr"])
                proxy_ndcgs.append(m["ndcg@10"])

        # Hand-labeled retrieval (if filled)
        labeled_recall_10 = None
        if labeled_queries:
            lq_texts = [f"{spec.get('query_prefix', '')}{q}" for q, _ in labeled_queries]
            lq_emb = np.ascontiguousarray(encoder.encode(lq_texts, batch_size=batch_size, show_progress_bar=False), dtype=np.float32)
            faiss.normalize_L2(lq_emb)
            _, lidx_mat = index.search(lq_emb, k=min(10, len(paper_ids)))
            l_recalls = []
            for qi, (_, rel_ids) in enumerate(labeled_queries):
                ranked = [paper_ids[int(j)] for j in lidx_mat[qi] if j >= 0]
                l_recalls.append(compute_retrieval_metrics(ranked, rel_ids)["recall@10"])
            labeled_recall_10 = float(np.mean(l_recalls))

        # Multi-seed link prediction (identical split per seed across all models)
        aucs, h10s, h20s, primary_per_seed = [], [], [], []
        proxy_r10_mean = float(np.mean(proxy_recalls_10)) if proxy_recalls_10 else 0.0
        for seed in seeds:
            lp_list = evaluate_link_prediction(G, embeddings=emb, paper_ids=paper_ids, test_ratio=0.2, seed=seed)
            cos_lp = next((x for x in lp_list if "Cosine" in x.method), None)
            if cos_lp:
                aucs.append(cos_lp.auc)
                h10s.append(cos_lp.hits_at_10)
                h20s.append(cos_lp.hits_at_20)
                comps = [cos_lp.auc, proxy_r10_mean]
                if labeled_recall_10 is not None:
                    comps.append(labeled_recall_10)
                primary_per_seed.append(float(np.mean(comps)))

        comm_map, modularity, _ = detect_hybrid_communities(G, papers_df, embeddings=emb)
        nmi, ari = compute_community_alignment(comm_map, papers_df)
        knn_acc = compute_category_knn_accuracy(emb, papers_df)

        p_mean = float(np.mean(primary_per_seed)) if primary_per_seed else proxy_r10_mean
        p_std = float(np.std(primary_per_seed)) if primary_per_seed else 0.0
        ci_lo, ci_hi = bootstrap_ci(primary_per_seed) if primary_per_seed else (p_mean, p_mean)

        rows.append({
            "model": name,
            "resolved_model": resolved_name,
            "dim": dim,
            "param_count": param_count or int(spec.get("approx_params_m", 0) * 1_000_000),
            "approx_params_m": spec.get("approx_params_m", 0.0),
            "proxy_recall@5": round(float(np.mean(proxy_recalls_5)) if proxy_recalls_5 else 0.0, 4),
            "proxy_recall@10": round(proxy_r10_mean, 4),
            "proxy_mrr": round(float(np.mean(proxy_mrrs)) if proxy_mrrs else 0.0, 4),
            "proxy_ndcg@10": round(float(np.mean(proxy_ndcgs)) if proxy_ndcgs else 0.0, 4),
            "labeled_recall@10": round(labeled_recall_10, 4) if labeled_recall_10 is not None else None,
            "lp_auc_mean": round(float(np.mean(aucs)) if aucs else 0.0, 4),
            "lp_auc_std": round(float(np.std(aucs)) if aucs else 0.0, 4),
            "lp_hits@10_mean": round(float(np.mean(h10s)) if h10s else 0.0, 4),
            "lp_hits@20_mean": round(float(np.mean(h20s)) if h20s else 0.0, 4),
            "community_nmi": nmi,
            "community_ari": ari,
            "community_modularity": round(modularity, 4),
            "category_knn_acc": knn_acc,
            "throughput_pps": throughput,
            "peak_memory_mb": peak_mb,
            "faiss_index_bytes": faiss_bytes,
            "primary_score_mean": round(p_mean, 4),
            "primary_score_std": round(p_std, 4),
            "primary_ci95_low": round(ci_lo, 4),
            "primary_ci95_high": round(ci_hi, 4),
        })

    decision = select_best_embedding_model(rows, num_papers=len(papers_df))
    payload = {
        "num_papers": len(papers_df),
        "num_edges": G.number_of_edges(),
        "seeds": list(seeds),
        "decision": decision,
        "models": rows,
    }

    (out_path / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_path / "results.csv", index=False)

    md_lines = [
        "# Embedding Model Comparison",
        "",
        f"Corpus: {len(papers_df)} papers, {G.number_of_edges()} edges | Seeds: {len(seeds)}",
        f"Status: **{'PROVISIONAL — ' + decision['reason'] if decision['provisional'] else 'FINAL — ' + str(decision['selected_model'])}**",
        "",
        "| Model | Dim | Proxy R@10 | Proxy MRR | LP ROC-AUC (mean±std) | kNN Acc | Modularity | Primary Score (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['dim']} | {r['proxy_recall@10']:.4f} | {r['proxy_mrr']:.4f} | "
            f"{r['lp_auc_mean']:.4f} ± {r['lp_auc_std']:.4f} | {r['category_knn_acc']:.4f} | "
            f"{r['community_modularity']:.4f} | {r['primary_score_mean']:.4f} ± {r['primary_score_std']:.4f} "
            f"[{r['primary_ci95_low']:.4f}, {r['primary_ci95_high']:.4f}] |"
        )
    (out_path / "results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    _write_bar_chart(rows, out_path / "comparison.png")

    decision_doc = Path("docs/embedding_decision.md")
    decision_doc.parent.mkdir(parents=True, exist_ok=True)
    decision_lines = [
        "# Embedding Model Selection Decision",
        "",
        f"- **Corpus Size:** {len(papers_df)} papers",
        f"- **Provisional:** {decision['provisional']}",
        f"- **Selected Model:** {decision['selected_model'] or 'None (refused)'}",
        f"- **Reason:** {decision['reason']}",
        "",
        "Selection rule: smallest model whose primary score (mean of link-prediction ROC-AUC, proxy Recall@10, and hand-labeled Recall@10 if filled) is within 1 standard deviation of the best, tie-breaking on throughput. Refuses to declare a winner below 500 papers.",
    ]
    decision_doc.write_text("\n".join(decision_lines) + "\n", encoding="utf-8")
    return payload
