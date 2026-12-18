"""
Advanced citation-network analytics:
  1. Intent-weighted PageRank + NLI contrasting-edge detection ("map of disagreement")
  2. Disruption Index (CD index) + cross-community bridge papers
  3. Hybrid communities (Leiden/Louvain on citation + embedding similarity) + TF-IDF auto-labeling
  4. Link prediction evaluation (Adamic-Adar, embedding cosine, hybrid) with AUC & Hits@k
  5. Topological + influence-ranked reading-path generator
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

from core.schemas import CommunitySummary, LinkPredictionMetrics, ReadingPathItem

logger = logging.getLogger(__name__)
_NLI_CACHE: Dict[str, Any] = {}

_CONTRAST_CUES = (
    "however",
    "unlike",
    "contrast",
    "contrary",
    "contradict",
    "fail to",
    "fails to",
    "limitation",
    "outperform",
    "refute",
    "inconsistent",
    "challenge",
    "disagree",
    "drawback",
    "shortcoming",
)

_SUPPORT_CUES = (
    "extend",
    "build on",
    "building on",
    "adopt",
    "follow",
    "following",
    "confirm",
    "consistent with",
    "inspired by",
    "based on",
)


def compute_intent_weighted_pagerank(G: nx.DiGraph, alpha: float = 0.85) -> Dict[int, float]:
    """Compute PageRank weighted by edge `weight` (intent + isInfluential)."""
    if G.number_of_nodes() == 0:
        return {}
    return {int(k): float(v) for k, v in nx.pagerank(G, alpha=alpha, weight="weight").items()}


def get_nli_pipeline(model_name: Optional[str] = None, use_nli: Optional[bool] = None) -> Any:
    """Lazy-load an optional local cross-encoder/NLI pipeline."""
    import config

    enabled = config.USE_NLI if use_nli is None else use_nli
    if not enabled:
        return None
    target_model = model_name or config.NLI_MODEL
    if not target_model:
        return None
    if target_model in _NLI_CACHE:
        return _NLI_CACHE[target_model]
    try:
        from transformers import pipeline

        pipe = pipeline("text-classification", model=target_model)
        _NLI_CACHE[target_model] = pipe
        return pipe
    except Exception as exc:
        logger.warning(
            "Could not load NLI model '%s' (%s); falling back to lexical contrasting-edge heuristic.",
            target_model,
            exc,
        )
        return None


def classify_citation_stance(
    citation_sentence: str,
    nli_pipeline: Any = None,
) -> Tuple[str, float, str]:
    """
    Classify a citation context as 'contrasting', 'supports', or 'neutral'.
    Returns (label, score, detector) where detector is 'nli' or 'lexical'.
    """
    text = (citation_sentence or "").strip()
    if not text:
        return "neutral", 0.0, "lexical"

    if nli_pipeline is not None:
        try:
            # Support both zero-shot-style dict output and CrossEncoder / text-classification output
            raw = nli_pipeline(text)
            if isinstance(raw, dict) and "labels" in raw and "scores" in raw:
                top_label = str(raw["labels"][0]).lower()
                top_score = float(raw["scores"][0])
            elif isinstance(raw, list) and raw and isinstance(raw[0], dict):
                top_label = str(raw[0].get("label", "")).lower()
                top_score = float(raw[0].get("score", 0.0))
            else:
                top_label = ""
                top_score = 0.0

            if "contradict" in top_label or "contrast" in top_label:
                return "contrasting", top_score, "nli"
            if "entail" in top_label or "support" in top_label:
                return "supports", top_score, "nli"
            if top_label:
                return "neutral", top_score, "nli"
        except Exception as exc:
            logger.warning("NLI inference failed (%s); falling back to lexical heuristic.", exc)

    lower = text.lower()
    contrast_hits = sum(1 for cue in _CONTRAST_CUES if cue in lower)
    support_hits = sum(1 for cue in _SUPPORT_CUES if cue in lower)
    if contrast_hits > support_hits:
        return "contrasting", min(0.95, 0.55 + 0.15 * contrast_hits), "lexical"
    if support_hits > 0:
        return "supports", min(0.95, 0.55 + 0.10 * support_hits), "lexical"
    return "neutral", 0.5, "lexical"


def detect_contrasting_edges(
    G: nx.DiGraph,
    nli_pipeline: Any = None,
    use_nli: Optional[bool] = None,
    nli_model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Annotate graph edges with NLI/lexical stance labels, detector, and return contrasting edges."""
    if nli_pipeline is None:
        nli_pipeline = get_nli_pipeline(model_name=nli_model, use_nli=use_nli)
        if nli_pipeline is None:
            logger.info("Contrasting-edge detection using lexical heuristic fallback.")

    contrasting = []
    for u, v, data in G.edges(data=True):
        sent = str(data.get("citation_sentence", "") or "")
        label, score, detector = classify_citation_stance(sent, nli_pipeline=nli_pipeline)
        data["nli_label"] = label
        data["nli_score"] = score
        data["detector"] = detector
        if label == "contrasting":
            contrasting.append(
                {
                    "source": int(u),
                    "target": int(v),
                    "citation_sentence": sent,
                    "nli_score": round(score, 3),
                    "detector": detector,
                }
            )
    return contrasting


def compute_disruption_index(G: nx.DiGraph) -> Dict[int, float]:
    """
    Compute the Funk & Owen-Smith / Wu et al. Consolidation-Disruption (CD) index.
    Edge direction convention: u -> v means paper u cites paper v.
      - References of focal paper p: R(p) = successors(p)
      - Citing papers of focal paper p: C(p) = predecessors(p)
      - n_i: citing papers in C(p) that cite NO paper in R(p) (disruptive)
      - n_j: citing papers in C(p) that cite p AND >=1 paper in R(p) (consolidating)
      - n_k: papers outside C(p) (and != p) that cite >=1 paper in R(p)
      - CD = (n_i - n_j) / (n_i + n_j + n_k) in [-1, 1]
    """
    cd_scores: Dict[int, float] = {}
    for p in G.nodes():
        refs = set(G.successors(p))
        citers = set(G.predecessors(p))

        if not citers and not refs:
            cd_scores[int(p)] = 0.0
            continue

        n_i = 0
        n_j = 0
        for c in citers:
            c_refs = set(G.successors(c))
            if c_refs & refs:
                n_j += 1
            else:
                n_i += 1

        ref_citers = set()
        for r in refs:
            ref_citers.update(G.predecessors(r))
        n_k = len(ref_citers - citers - {p})

        denom = n_i + n_j + n_k
        cd_scores[int(p)] = float((n_i - n_j) / denom) if denom > 0 else 0.0

    return cd_scores


def compute_bridge_papers(
    G: nx.DiGraph,
    communities: Dict[int, int],
    papers_df: Optional[pd.DataFrame] = None,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Identify bridge papers with high betweenness centrality that connect distinct communities.
    """
    if G.number_of_nodes() == 0:
        return []

    betweenness = nx.betweenness_centrality(G)
    results = []
    for node in G.nodes():
        nid = int(node)
        node_comm = communities.get(nid, -1)
        neighbors = set(G.successors(node)) | set(G.predecessors(node))
        neighbor_comms = {communities.get(int(nb), -1) for nb in neighbors} - {node_comm, -1}
        cross_edges = sum(
            1 for nb in neighbors if communities.get(int(nb), -1) not in (node_comm, -1)
        )
        score = float(betweenness[node]) * (1.0 + 0.5 * len(neighbor_comms))
        title = ""
        if papers_df is not None and "paper_id" in papers_df.columns:
            match = papers_df[papers_df["paper_id"] == nid]
            if len(match) > 0:
                title = str(match.iloc[0]["title"])
        results.append(
            {
                "paper_id": nid,
                "title": title,
                "community": node_comm,
                "betweenness": float(betweenness[node]),
                "connected_communities": len(neighbor_comms),
                "cross_community_edges": cross_edges,
                "bridge_score": score,
            }
        )

    results.sort(key=lambda r: (r["bridge_score"], r["cross_community_edges"]), reverse=True)
    return results[:top_k]


def detect_hybrid_communities(
    G: nx.DiGraph,
    papers_df: pd.DataFrame,
    embeddings: Optional[np.ndarray] = None,
    sim_threshold: float = 0.55,
    sim_top_k: int = 3,
    citation_weight: float = 1.0,
    semantic_weight: float = 0.5,
    resolution: float = 1.0,
) -> Tuple[Dict[int, int], float, List[CommunitySummary]]:
    """
    Detect communities on a hybrid graph (citation edges + embedding k-NN similarity edges).
    Uses Leiden (if leidenalg + igraph are installed) or Louvain, and auto-labels clusters
    with c-TF-IDF / TF-IDF keywords.
    """
    hybrid = nx.Graph()
    node_ids = [int(n) for n in G.nodes()]
    hybrid.add_nodes_from(node_ids)

    for u, v, data in G.edges(data=True):
        w = float(data.get("weight", 1.0)) * citation_weight
        if hybrid.has_edge(int(u), int(v)):
            hybrid[int(u)][int(v)]["weight"] += w
        else:
            hybrid.add_edge(int(u), int(v), weight=w)

    if embeddings is not None and len(embeddings) == len(papers_df) and len(papers_df) > 1:
        emb = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        emb_norm = emb / norms
        sim_matrix = emb_norm @ emb_norm.T
        pids = [int(pid) for pid in papers_df["paper_id"].tolist()]
        for i, pid_i in enumerate(pids):
            if pid_i not in hybrid:
                continue
            sims = sim_matrix[i]
            top_indices = np.argsort(sims)[::-1][1 : sim_top_k + 1]
            for j in top_indices:
                if sims[j] >= sim_threshold:
                    pid_j = pids[int(j)]
                    if pid_j in hybrid and pid_i != pid_j:
                        w = float(sims[j]) * semantic_weight
                        if hybrid.has_edge(pid_i, pid_j):
                            hybrid[pid_i][pid_j]["weight"] += w
                        else:
                            hybrid.add_edge(pid_i, pid_j, weight=w)

    if hybrid.number_of_nodes() == 0:
        return {}, 0.0, []

    communities_list: List[set] = []
    try:
        import igraph as ig  # type: ignore
        import leidenalg  # type: ignore

        idx_to_node = list(hybrid.nodes())
        node_to_idx = {n: idx for idx, n in enumerate(idx_to_node)}
        ig_edges = [(node_to_idx[u], node_to_idx[v]) for u, v in hybrid.edges()]
        weights = [hybrid[u][v].get("weight", 1.0) for u, v in hybrid.edges()]
        ig_graph = ig.Graph(n=len(idx_to_node), edges=ig_edges, directed=False)
        part = leidenalg.find_partition(
            ig_graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=weights if ig_edges else None,
            resolution_parameter=resolution,
        )
        communities_list = [{idx_to_node[i] for i in comm} for comm in part]
    except ImportError:
        if hybrid.number_of_edges() > 0:
            communities_list = list(
                nx.community.louvain_communities(hybrid, weight="weight", resolution=resolution, seed=42)
            )
        else:
            communities_list = [{n} for n in hybrid.nodes()]

    # Deterministic ordering: largest communities first
    communities_list.sort(key=len, reverse=True)
    comm_map: Dict[int, int] = {}
    for cid, comm in enumerate(communities_list):
        for pid in comm:
            comm_map[int(pid)] = cid

    modularity = (
        float(nx.community.modularity(hybrid, communities_list, weight="weight"))
        if hybrid.number_of_edges() > 0 and len(communities_list) > 0
        else 0.0
    )

    pagerank = compute_intent_weighted_pagerank(G) if G.number_of_edges() > 0 else {n: 0.0 for n in node_ids}
    summaries = label_communities(comm_map, papers_df, pagerank)
    return comm_map, modularity, summaries


def label_communities(
    comm_map: Dict[int, int],
    papers_df: pd.DataFrame,
    pagerank: Optional[Dict[int, float]] = None,
    top_n_keywords: int = 4,
) -> List[CommunitySummary]:
    """Auto-label each community using TF-IDF keywords over titles + abstracts."""
    if not comm_map or papers_df.empty:
        return []

    grouped_texts: Dict[int, List[str]] = {}
    grouped_ids: Dict[int, List[int]] = {}
    for _, row in papers_df.iterrows():
        pid = int(row["paper_id"])
        cid = comm_map.get(pid)
        if cid is None:
            continue
        text = f"{row.get('title', '')} {row.get('summary', '')}"
        grouped_texts.setdefault(cid, []).append(text)
        grouped_ids.setdefault(cid, []).append(pid)

    cids = sorted(grouped_texts.keys())
    corpus = [" ".join(grouped_texts[cid]) for cid in cids]

    keywords_by_cid: Dict[int, List[str]] = {cid: [] for cid in cids}
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=500, ngram_range=(1, 2))
        mat = vec.fit_transform(corpus)
        terms = np.array(vec.get_feature_names_out())
        for row_idx, cid in enumerate(cids):
            scores = mat[row_idx].toarray().ravel()
            top_idx = np.argsort(scores)[::-1][:top_n_keywords]
            keywords_by_cid[cid] = [str(terms[i]) for i in top_idx if scores[i] > 0]
    except ValueError:
        pass

    summaries = []
    for cid in cids:
        pids = grouped_ids[cid]
        kws = keywords_by_cid[cid]
        label = " / ".join(kws[:3]).title() if kws else f"Cluster {cid}"
        pr_vals = [pagerank.get(pid, 0.0) for pid in pids] if pagerank else [0.0]
        top_pids = sorted(pids, key=lambda p: (pagerank or {}).get(p, 0.0), reverse=True)[:5]
        summaries.append(
            CommunitySummary(
                community_id=cid,
                label=label,
                keywords=kws,
                size=len(pids),
                avg_pagerank=float(np.mean(pr_vals)) if pr_vals else 0.0,
                top_paper_ids=top_pids,
            )
        )
    summaries.sort(key=lambda s: s.size, reverse=True)
    return summaries


def evaluate_link_prediction(
    G: nx.DiGraph,
    embeddings: Optional[np.ndarray] = None,
    paper_ids: Optional[Sequence[int]] = None,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> List[LinkPredictionMetrics]:
    """
    Hold out `test_ratio` of edges and evaluate link prediction using:
      - Adamic-Adar (graph-only)
      - Embedding Cosine (text-only)
      - Hybrid (normalized Adamic-Adar + cosine)
    Reports ROC-AUC, Hits@10, and Hits@20.
    """
    edges = [(int(u), int(v)) for u, v in G.edges() if u != v]
    if len(edges) < 5:
        return []

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(edges))
    n_test = max(1, int(round(len(edges) * test_ratio)))
    test_edges = [edges[i] for i in indices[:n_test]]
    train_edges = [edges[i] for i in indices[n_test:]]

    train_G = nx.DiGraph()
    train_G.add_nodes_from(int(n) for n in G.nodes())
    train_G.add_edges_from(train_edges)
    undir_train = train_G.to_undirected()

    existing_set = set(edges)
    nodes = [int(n) for n in G.nodes()]
    neg_candidates = []
    for u in nodes:
        for v in nodes:
            if u != v and (u, v) not in existing_set:
                neg_candidates.append((u, v))
    if not neg_candidates:
        return []

    n_neg = min(len(neg_candidates), max(len(test_edges) * 4, 50))
    neg_idx = rng.choice(len(neg_candidates), size=n_neg, replace=False)
    neg_edges = [neg_candidates[int(i)] for i in neg_idx]

    eval_pairs = test_edges + neg_edges
    labels = np.array([1] * len(test_edges) + [0] * len(neg_edges), dtype=int)

    # 1. Adamic-Adar on undirected training graph
    aa_map: Dict[Tuple[int, int], float] = {}
    valid_pairs = [(u, v) for u, v in eval_pairs if u in undir_train and v in undir_train]
    for u, v, score in nx.adamic_adar_index(undir_train, valid_pairs):
        aa_map[(int(u), int(v))] = float(score)
        aa_map[(int(v), int(u))] = float(score)
    aa_scores = np.array([aa_map.get((u, v), 0.0) for u, v in eval_pairs], dtype=np.float32)

    # 2. Embedding cosine similarity
    cos_scores = np.zeros(len(eval_pairs), dtype=np.float32)
    has_emb = embeddings is not None and paper_ids is not None and len(embeddings) == len(paper_ids)
    if has_emb:
        emb = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        emb_norm = emb / norms
        pid_to_row = {int(pid): idx for idx, pid in enumerate(paper_ids)}
        for idx, (u, v) in enumerate(eval_pairs):
            ri = pid_to_row.get(u)
            rj = pid_to_row.get(v)
            if ri is not None and rj is not None:
                cos_scores[idx] = float(np.dot(emb_norm[ri], emb_norm[rj]))

    def _score_metrics(name: str, scores: np.ndarray) -> LinkPredictionMetrics:
        auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.5
        ranked = np.argsort(scores)[::-1]
        hits_10 = float(labels[ranked[:10]].sum() / len(test_edges))
        hits_20 = float(labels[ranked[:20]].sum() / len(test_edges))
        return LinkPredictionMetrics(
            method=name,
            auc=round(auc, 4),
            hits_at_10=round(hits_10, 4),
            hits_at_20=round(hits_20, 4),
            num_test_edges=len(test_edges),
        )

    results = [_score_metrics("Adamic-Adar (Graph)", aa_scores)]
    if has_emb:
        results.append(_score_metrics("Embedding Cosine (Text)", cos_scores))
        aa_max = float(aa_scores.max()) if aa_scores.max() > 0 else 1.0
        hybrid_scores = 0.5 * (aa_scores / aa_max) + 0.5 * np.clip(cos_scores, 0.0, 1.0)
        results.append(_score_metrics("Hybrid (Graph + Text)", hybrid_scores))

    return results


def generate_reading_path(
    G: nx.DiGraph,
    papers_df: pd.DataFrame,
    seed_paper_ids: Optional[Sequence[int]] = None,
    k: int = 8,
) -> List[ReadingPathItem]:
    """
    Order papers into an 8-paper foundational-to-recent reading path using
    citation dependency order (foundational cited works first), PageRank, and betweenness.
    """
    if G.number_of_nodes() == 0 or papers_df.empty:
        return []

    if seed_paper_ids:
        sub_nodes = set(int(p) for p in seed_paper_ids if int(p) in G.nodes())
        for pid in list(sub_nodes):
            sub_nodes.update(int(n) for n in G.successors(pid))
            sub_nodes.update(int(n) for n in G.predecessors(pid))
        subG = G.subgraph(sub_nodes).copy() if sub_nodes else G.copy()
    else:
        subG = G.copy()

    pagerank = compute_intent_weighted_pagerank(subG)
    betweenness = {int(n): float(v) for n, v in nx.betweenness_centrality(subG).items()}

    # Pick top-k candidates by combined influence + bridge score
    ranked_nodes = sorted(
        [int(n) for n in subG.nodes()],
        key=lambda n: 0.7 * pagerank.get(n, 0.0) + 0.3 * betweenness.get(n, 0.0),
        reverse=True,
    )[:k]

    # Build prerequisite DAG: if u cites v (u -> v), read v before u (v -> u in reading order)
    read_dag = nx.DiGraph()
    read_dag.add_nodes_from(ranked_nodes)
    for u in ranked_nodes:
        for v in ranked_nodes:
            if u != v and subG.has_edge(u, v):
                read_dag.add_edge(v, u)

    # Break any cycles by removing lowest-weight edge until DAG
    while not nx.is_directed_acyclic_graph(read_dag):
        cycle = nx.find_cycle(read_dag)
        read_dag.remove_edge(*cycle[-1][:2])

    # Topological sort with tie-breaking by publication year then PageRank
    year_lookup: Dict[int, int] = {}
    for _, row in papers_df.iterrows():
        m = re.search(r"(19|20)\d{2}", str(row.get("published", "")))
        year_lookup[int(row["paper_id"])] = int(m.group(0)) if m else 9999

    ordered_ids = list(
        nx.lexicographical_topological_sort(
            read_dag,
            key=lambda n: (year_lookup.get(n, 9999), -pagerank.get(n, 0.0)),
        )
    )

    items: List[ReadingPathItem] = []
    for step, pid in enumerate(ordered_ids, start=1):
        match = papers_df[papers_df["paper_id"] == pid]
        if len(match) == 0:
            continue
        row = match.iloc[0]
        pr = pagerank.get(pid, 0.0)
        bw = betweenness.get(pid, 0.0)
        in_deg = G.in_degree(pid) if pid in G else 0
        if step == 1 or in_deg > 0 and bw == 0:
            rationale = f"Foundational anchor (cited {in_deg}x in corpus, PageRank {pr:.4f})."
        elif bw > 0.01:
            rationale = f"Cross-topic bridge paper (betweenness {bw:.4f}, PageRank {pr:.4f})."
        else:
            rationale = f"Builds on earlier steps (PageRank {pr:.4f})."

        items.append(
            ReadingPathItem(
                step=step,
                paper_id=pid,
                title=str(row["title"]),
                authors=str(row.get("authors", "Unknown")),
                published=str(row.get("published", "")),
                pagerank=round(pr, 6),
                betweenness=round(bw, 6),
                rationale=rationale,
            )
        )
    return items


def compute_community_alignment(
    comm_map: Dict[int, int],
    papers_df: pd.DataFrame,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute NMI and ARI of detected communities against primary arXiv categories."""
    if not comm_map or papers_df.empty or "categories" not in papers_df.columns:
        return None, None

    y_true = []
    y_pred = []
    for _, row in papers_df.iterrows():
        pid = int(row["paper_id"])
        if pid in comm_map:
            cat = str(row["categories"]).split(",")[0].strip()
            y_true.append(cat)
            y_pred.append(comm_map[pid])

    if len(set(y_true)) < 2 or len(y_true) < 2:
        return None, None

    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    return round(nmi, 4), round(ari, 4)


def compute_field_growth(papers_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Compute papers per year and cumulative field growth curve."""
    if papers_df.empty or "published" not in papers_df.columns:
        return []
    years = pd.to_datetime(papers_df["published"], errors="coerce").dt.year.dropna().astype(int)
    if len(years) == 0:
        return []
    counts = years.value_counts().sort_index()
    cumulative = 0
    rows = []
    for yr, cnt in counts.items():
        cumulative += int(cnt)
        rows.append({"year": int(yr), "papers": int(cnt), "cumulative": cumulative})
    return rows


def detect_emerging_clusters(
    papers_df: pd.DataFrame,
    comm_map: Dict[int, int],
    recent_years: int = 2,
    summaries: Optional[List[CommunitySummary]] = None,
) -> List[Dict[str, Any]]:
    """
    Detect emerging clusters by comparing each community's paper share in the last
    `recent_years` against its share in earlier years, plus a burst/growth score.
    """
    if papers_df.empty or not comm_map or "published" not in papers_df.columns:
        return []

    df = papers_df.copy()
    df["_year"] = pd.to_datetime(df["published"], errors="coerce").dt.year
    df = df.dropna(subset=["_year"]).copy()
    df["_year"] = df["_year"].astype(int)
    df["_comm"] = df["paper_id"].astype(int).map(comm_map)
    df = df.dropna(subset=["_comm"]).copy()
    df["_comm"] = df["_comm"].astype(int)
    if df.empty:
        return []

    max_year = int(df["_year"].max())
    cutoff = max_year - max(1, recent_years) + 1
    recent_df = df[df["_year"] >= cutoff]
    earlier_df = df[df["_year"] < cutoff]

    total_recent = max(1, len(recent_df))
    total_earlier = max(1, len(earlier_df))
    label_map = {s.community_id: s.label for s in (summaries or [])}

    results = []
    for cid in sorted(df["_comm"].unique()):
        cid_int = int(cid)
        rec_cnt = int((recent_df["_comm"] == cid_int).sum())
        ear_cnt = int((earlier_df["_comm"] == cid_int).sum())
        rec_share = rec_cnt / total_recent
        ear_share = ear_cnt / total_earlier if len(earlier_df) > 0 else 0.0
        share_growth = rec_share - ear_share
        # Smoothed Kleinberg-style burst ratio
        burst_score = (rec_share + 0.01) / (ear_share + 0.01)
        results.append(
            {
                "community_id": cid_int,
                "label": label_map.get(cid_int, f"Community {cid_int}"),
                "total_papers": int((df["_comm"] == cid_int).sum()),
                "recent_papers": rec_cnt,
                "earlier_papers": ear_cnt,
                "recent_share": round(rec_share, 4),
                "earlier_share": round(ear_share, 4),
                "share_growth": round(share_growth, 4),
                "burst_score": round(burst_score, 4),
                "window": f"{cutoff}-{max_year}",
            }
        )

    results.sort(key=lambda r: (r["share_growth"], r["burst_score"]), reverse=True)
    return results
