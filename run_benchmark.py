import time
import psutil
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder


def join_fields(df: pd.DataFrame, fields):
    return df[fields].fillna("").astype(str).agg(" ".join, axis=1).str.strip()


def recall_at_k(ranked, gold, k):
    hit = 0
    for qid, cands in ranked.items():
        g = gold.get(qid)
        if g is None:
            continue
        if g in cands[:k]:
            hit += 1
    return hit / max(1, len(gold))


def mrr(ranked, gold):
    s = 0.0
    for qid, cands in ranked.items():
        g = gold.get(qid)
        if g is None:
            continue
        rr = 0.0
        for i, cid in enumerate(cands, start=1):
            if cid == g:
                rr = 1.0 / i
                break
        s += rr
    return s / max(1, len(gold))


def precision_at_1(ranked, gold):
    hit = 0
    for qid, cands in ranked.items():
        g = gold.get(qid)
        if g is None or len(cands) == 0:
            continue
        if cands[0] == g:
            hit += 1
    return hit / max(1, len(gold))


def load_data(cfg):
    q = pd.read_csv(cfg["data"]["queries_path"])
    c = pd.read_csv(cfg["data"]["catalog_path"])
    labels = pd.read_csv(cfg["data"]["label_path"])
    gold = dict(zip(labels[cfg["data"]["query_id"]], labels[cfg["data"]["catalog_id"]]))
    return q, c, gold


def tfidf_retrieve(q_texts, c_texts, top_k, ngram_range, max_features):
    t0 = time.perf_counter()
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=tuple(ngram_range),
        max_features=max_features,
    )
    Xc = vec.fit_transform(c_texts)
    Xq = vec.transform(q_texts)
    # cosine via L2-normalization then dot
    Xc = normalize(Xc)
    Xq = normalize(Xq)
    scores = Xq @ Xc.T  # sparse
    scores_dense = scores.toarray()
    ranked_idx = np.argpartition(
        -scores_dense, kth=min(top_k, scores_dense.shape[1] - 1), axis=1
    )[:, :top_k]
    # sort within top_k
    ranked = []
    for i in range(ranked_idx.shape[0]):
        idx = ranked_idx[i]
        sc = scores_dense[i, idx]
        order = idx[np.argsort(-sc)]
        ranked.append(order.tolist())
    t1 = time.perf_counter()
    return ranked, (t1 - t0)


def biencoder_faiss_retrieve(q_texts, c_texts, model_name, batch_size, top_k):
    t0 = time.perf_counter()
    # use MPS on Apple Silicon if available, otherwise CPU
    try:
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        device = "cpu"

    model = SentenceTransformer(model_name, device=device)
    c_emb = model.encode(
        c_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    q_emb = model.encode(
        q_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    dim = c_emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(c_emb)
    _, I = index.search(q_emb, top_k)
    t1 = time.perf_counter()
    return I.tolist(), (t1 - t0)


def crossencoder_rerank(q_texts, c_texts, initial_I, model_name, batch_size, top_k):
    # rerank only within candidates in initial_I and keep top_k
    t0 = time.perf_counter()
    try:
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        device = "cpu"

    ce = CrossEncoder(model_name, device=device)
    reranked = []
    for qi, cand_idx in enumerate(tqdm(initial_I, desc="Cross-encoder rerank")):
        pairs = [(q_texts[qi], c_texts[j]) for j in cand_idx]
        ce_scores = ce.predict(pairs, batch_size=batch_size)
        order = np.argsort(-np.asarray(ce_scores))
        reranked.append([cand_idx[j] for j in order[:top_k]])
    t1 = time.perf_counter()
    return reranked, (t1 - t0)


def main():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    q, c, gold = load_data(cfg)

    q_texts = join_fields(q, cfg["data"]["query_text_fields"]).tolist()
    c_texts = join_fields(c, cfg["data"]["catalog_text_fields"]).tolist()

    qids = q[cfg["data"]["query_id"]].astype(str).tolist()
    cids = c[cfg["data"]["catalog_id"]].astype(str).tolist()

    process = psutil.Process()
    mem0 = process.memory_info().rss / (1024**2)

    # --- TF-IDF baseline ---
    I_tfidf, t_tfidf = tfidf_retrieve(
        q_texts,
        c_texts,
        top_k=cfg["blocking"]["top_k"],
        ngram_range=cfg["blocking"]["ngram_range"],
        max_features=cfg["blocking"]["max_features"],
    )
    ranked_tfidf = {
        qid: [cids[j] for j in I_tfidf[i]] for i, qid in enumerate(qids)
    }

    # --- Bi-encoder + FAISS ---
    I_bi, t_bi = biencoder_faiss_retrieve(
        q_texts,
        c_texts,
        model_name=cfg["biencoder"]["model"],
        batch_size=cfg["biencoder"]["batch_size"],
        top_k=cfg["biencoder"]["top_k"],
    )
    ranked_bi = {qid: [cids[j] for j in I_bi[i]] for i, qid in enumerate(qids)}

    # --- Cross-encoder rerank (on bi-encoder candidates) ---
    I_ce, t_ce = crossencoder_rerank(
        q_texts,
        c_texts,
        initial_I=I_bi,
        model_name=cfg["crossencoder"]["model"],
        batch_size=cfg["crossencoder"]["batch_size"],
        top_k=cfg["crossencoder"]["top_k"],
    )
    ranked_ce = {qid: [cids[j] for j in I_ce[i]] for i, qid in enumerate(qids)}

    mem1 = process.memory_info().rss / (1024**2)

    # metrics
    ks = cfg["eval"]["ks"]

    def report(name, ranked):
        print(f"\n== {name} ==")
        print(f"MRR: {mrr(ranked, gold):.4f}")
        print(f"P@1: {precision_at_1(ranked, gold):.4f}")
        for k in ks:
            print(f"Recall@{k}: {recall_at_k(ranked, gold, k):.4f}")

    report("TF-IDF", ranked_tfidf)
    report("Bi-encoder (FAISS)", ranked_bi)
    report("Bi-encoder + Cross-encoder", ranked_ce)

    print("\n== Timing (seconds) ==")
    print(f"TF-IDF retrieve: {t_tfidf:.2f}")
    print(f"Bi-encoder+FAISS: {t_bi:.2f}")
    print(f"Cross-encoder rerank: {t_ce:.2f}")

    print("\n== Memory ==")
    print(f"RSS delta (MB): {mem1 - mem0:.2f}")


if __name__ == "__main__":
    main()


