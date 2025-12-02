#!/usr/bin/env python3
import argparse
import time
import pickle
import os
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np


# ---------- I/O: fvecs / ivecs ----------

def read_fvecs(path: str) -> np.ndarray:
    x = np.fromfile(path, dtype='int32')
    if x.size == 0:
        raise ValueError(f"Empty fvecs file: {path}")
    d = x[0]
    if x.size % (d + 1) != 0:
        raise ValueError(f"File {path} seems corrupted: size not divisible by (d+1)")
    x = x.reshape(-1, d + 1)
    # 여기서 view('float32')로 비트 해석만 바꾸는 게 포인트
    return x[:, 1:].view('float32')


def read_ivecs(path: str) -> np.ndarray:
    """
    Read .ivecs file into int32 array of shape (N, d).
    """
    x = np.fromfile(path, dtype='int32')
    if x.size == 0:
        raise ValueError(f"Empty ivecs file: {path}")
    d = x[0]
    if x.size % (d + 1) != 0:
        raise ValueError(f"File {path} seems corrupted: size not divisible by (d+1)")
    x = x.reshape(-1, d + 1)
    return x[:, 1:]


# ---------- E2LSH (L2 p-stable LSH) ----------

@dataclass
class LSHModel:
    """
    E2LSH model for L2:
    - a: shape (T, B, d) Gaussian vectors
    - b: shape (T, B) uniform in [0, W)
    - W: bucket width
    - hash_tables: list length T, each is dict[key, List[int]]
      where key is a tuple of B integers (h1,...,hB)
    - dim: original vector dimension
    - num_points: number of base vectors
    - params: dict for meta-info (B, T, W, etc.)
    """
    a: np.ndarray           # (T, B, d)
    b: np.ndarray           # (T, B)
    W: float
    hash_tables: List[Dict[Tuple[int, ...], List[int]]]
    dim: int
    num_points: int
    params: Dict[str, Any]


class LSHIndex:
    def __init__(self,
                 B: int,
                 T: int,
                 dim: int,
                 W: float = 10.0,
                 seed: int = 42):
        """
        E2LSH for L2 distance.

        :param B: number of hash functions per table (k)
        :param T: number of tables
        :param dim: vector dimension (e.g., 128 for SIFT)
        :param W: bucket width parameter
        :param seed: random seed for reproducibility
        """
        self.B = B
        self.T = T
        self.dim = dim
        self.W = float(W)
        self.rng = np.random.RandomState(seed)

        # a: Gaussian random vectors (T, B, d)
        self.a = self.rng.randn(T, B, dim).astype('float32')
        # b: uniform offsets in [0, W)
        self.b = self.rng.uniform(0.0, self.W, size=(T, B)).astype('float32')

        # hash tables: one dict per table
        # key: tuple of B ints (h1,...,hB)
        self.hash_tables: List[Dict[Tuple[int, ...], List[int]]] = [
            {} for _ in range(T)
        ]

    def _hash_vector(self, x: np.ndarray, table_id: int) -> Tuple[int, ...]:
        """
        Compute E2LSH hash code (tuple of B ints) for a single vector x for one table.
        h_j(x) = floor((a_j · x + b_j) / W)
        """
        # proj: (B,)
        proj = self.a[table_id] @ x + self.b[table_id]
        h = np.floor(proj / self.W).astype(np.int64)  # (B,)
        # tuple is hashable, can be dict key
        return tuple(int(v) for v in h)

    def build(self, base: np.ndarray):
        """
        Build hash tables over base vectors.
        base: (N, d)
        """
        N, d = base.shape
        assert d == self.dim, "base dimension mismatch"

        for i in range(N):
            x = base[i]
            for t in range(self.T):
                key = self._hash_vector(x, t)
                bucket = self.hash_tables[t].setdefault(key, [])
                bucket.append(i)

    def query(self,
              q: np.ndarray,
              base: np.ndarray,
              K: int = 10,
              C: int = 1000) -> List[int]:
        """
        Query one vector q using LSH and return indices of top-K candidates by L2 distance.

        :param q: query vector (d,)
        :param base: base dataset (N, d)
        :param K: number of neighbors to return (this is the K in K-recall@K)
        :param C: maximum number of candidates (distance evaluations) per query
        :return: list of indices (length <= K)
        """
        assert q.shape[0] == self.dim

        candidates = set()

        # gather candidates from all tables (with cap C)
        for t in range(self.T):
            key = self._hash_vector(q, t)
            bucket = self.hash_tables[t].get(key, [])
            for idx in bucket:
                candidates.add(idx)
                if len(candidates) >= C:
                    break
            if len(candidates) >= C:
                break

        if not candidates:
            return []

        cand_list = np.array(list(candidates), dtype=np.int32)
        diff = base[cand_list] - q  # (Nc, d)
        dists = np.einsum('ij,ij->i', diff, diff)  # squared L2

        K_eff = min(K, len(cand_list))
        top_idx = np.argpartition(dists, K_eff - 1)[:K_eff]
        top_idx = top_idx[np.argsort(dists[top_idx])]
        return cand_list[top_idx].tolist()

    # ----- Serialization -----

    def to_model(self, num_points: int) -> LSHModel:
        return LSHModel(
            a=self.a,
            b=self.b,
            W=self.W,
            hash_tables=self.hash_tables,
            dim=self.dim,
            num_points=num_points,
            params={
                "B": self.B,
                "T": self.T,
                "W": self.W,
            },
        )

    @staticmethod
    def from_model(model: LSHModel) -> "LSHIndex":
        B = model.params["B"]
        T = model.params["T"]
        dim = model.dim
        W = model.params.get("W", model.W)
        index = LSHIndex(B=B, T=T, dim=dim, W=W, seed=0)  # seed irrelevant when restoring
        index.a = model.a
        index.b = model.b
        index.hash_tables = model.hash_tables
        return index


# ---------- Train / Test pipelines ----------

def train(args):
    # base_dir는 모델/로그 저장용
    os.makedirs(args.base_dir, exist_ok=True)

    print(f"[train] base_dir (for model/logs) = {args.base_dir}")
    print(f"[train] Loading base vectors from {args.base}")
    base = read_fvecs(args.base)
    N, d = base.shape
    print(f"[train] base shape: {base.shape} (N={N}, d={d})")

    print(f"[train] Building E2LSH index: B={args.B} hashes, T={args.T} tables, W={args.W}, seed={args.seed}")
    index = LSHIndex(B=args.B, T=args.T, dim=d, W=args.W, seed=args.seed)
    index.build(base)

    # 모델 저장 경로: base_dir + model_name
    model_name = args.model_name
    if not model_name.endswith(".pkl"):
        model_name = model_name + ".pkl"
    model_path = os.path.join(args.base_dir, model_name)

    print(f"[train] Saving model to {model_path}")
    model = index.to_model(num_points=N)
    with open(model_path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ----- 학습 로그 (버킷 통계) -----
    log_path = model_path + ".train.log"
    print(f"[train] Writing training log to {log_path}")

    lines = []
    lines.append(f"Train log for model: {model_path}\n")
    lines.append(f"B (hashes per table): {args.B}\n")
    lines.append(f"T (num tables): {args.T}\n")
    lines.append(f"W (bucket width): {args.W}\n")
    lines.append(f"N (num base points): {N}\n\n")

    for t in range(index.T):
        table = index.hash_tables[t]
        num_buckets = len(table)
        bucket_sizes = [len(v) for v in table.values()]
        if bucket_sizes:
            min_size = int(np.min(bucket_sizes))
            max_size = int(np.max(bucket_sizes))
            mean_size = float(np.mean(bucket_sizes))
        else:
            min_size = max_size = 0
            mean_size = 0.0

        lines.append(f"[Table {t}]\n")
        lines.append(f"  num_nonempty_buckets: {num_buckets}\n")
        lines.append(f"  bucket_size_min: {min_size}\n")
        lines.append(f"  bucket_size_max: {max_size}\n")
        lines.append(f"  bucket_size_mean: {mean_size:.4f}\n\n")

    with open(log_path, "w") as f:
        f.writelines(lines)

    # 콘솔에도 간단 요약
    print("========== Train Summary ==========")
    print(f"Model path: {model_path}")
    print(f"B = {args.B}, T = {args.T}, W = {args.W}, N = {N}")
    for t in range(index.T):
        table = index.hash_tables[t]
        num_buckets = len(table)
        bucket_sizes = [len(v) for v in table.values()]
        if bucket_sizes:
            min_size = int(np.min(bucket_sizes))
            max_size = int(np.max(bucket_sizes))
            mean_size = float(np.mean(bucket_sizes))
        else:
            min_size = max_size = 0
            mean_size = 0.0
        print(f"  Table {t}: buckets={num_buckets}, min={min_size}, max={max_size}, mean={mean_size:.2f}")
    print("===================================")
    print("[train] Done.")


def test(args):
    # base_dir는 로그 저장 위치
    os.makedirs(args.base_dir, exist_ok=True)

    print(f"[test] base_dir (for logs) = {args.base_dir}")
    print(f"[test] Loading base vectors from {args.base}")
    base = read_fvecs(args.base)
    N, d = base.shape
    print(f"[test] base shape: {base.shape}")

    print(f"[test] Loading queries from {args.query}")
    queries = read_fvecs(args.query)
    Q, dq = queries.shape
    print(f"[test] queries shape: {queries.shape}")
    assert d == dq, "base/query dimension mismatch"

    print(f"[test] Loading groundtruth from {args.gt}")
    gt = read_ivecs(args.gt)  # (Q, K_gt)
    assert gt.shape[0] == Q, "gt/query count mismatch"
    print(f"[test] gt shape: {gt.shape}")

    K_eval = args.K
    C = args.C
    print(f"[test] Evaluating K-recall@K with K={K_eval}, candidate cap C={C}")

    print(f"[test] Loading model from {args.model}")
    with open(args.model, "rb") as f:
        model: LSHModel = pickle.load(f)
    index = LSHIndex.from_model(model)
    assert index.dim == d, "model/base dimension mismatch"

    # 전체 평가
    total_recall = 0.0
    latencies = []

    for i in range(Q):
        q = queries[i]

        t0 = time.perf_counter()
        pred = index.query(q, base, K=K_eval, C=C)
        t1 = time.perf_counter()

        latencies.append((t1 - t0) * 1000.0)  # ms

        if len(pred) == 0:
            recall_i = 0.0
        else:
            true_neighbors = gt[i, :K_eval]
            inter = len(set(pred) & set(true_neighbors))
            recall_i = inter / float(K_eval)
        total_recall += recall_i

        if (i + 1) % 1000 == 0:
            print(f"[test] processed {i+1}/{Q} queries...")

    avg_recall = total_recall / Q
    avg_latency_ms = float(np.mean(latencies))

    print("========== Evaluation Result ==========")
    print(f"K-recall@K (K={K_eval}): {avg_recall:.4f}")
    print(f"Average query latency: {avg_latency_ms:.3f} ms")
    print("=======================================")

    # ----- inference 로그 파일 -----
    model_basename = os.path.basename(args.model)
    log_name = f"eval_{model_basename}_K{K_eval}_C{C}.log"
    log_path = os.path.join(args.base_dir, log_name)
    print(f"[test] Writing inference log to {log_path}")

    lines = []
    lines.append(f"Inference log for model: {args.model}\n")
    lines.append(f"K-recall@K (K={K_eval}): {avg_recall:.6f}\n")
    lines.append(f"Average query latency (ms): {avg_latency_ms:.6f}\n")
    lines.append(f"Num queries: {Q}\n\n")

    # ----- 랜덤 쿼리 샘플 분석 -----
    num_inspect = args.inspect_queries
    if num_inspect > 0:
        rng = np.random.RandomState(0)
        inspect_count = min(num_inspect, Q)
        inspect_ids = rng.choice(Q, size=inspect_count, replace=False)
        lines.append(f"Inspecting {inspect_count} random queries:\n\n")

        for qi in inspect_ids:
            q = queries[qi]
            gt_topk = gt[qi, :K_eval].tolist()

            # 테이블별 bucket size / 후보 수 (no cap)
            per_table_bucket_sizes = []
            all_candidates = set()
            tables_with_collision = 0

            for t in range(index.T):
                key = index._hash_vector(q, t)
                bucket = index.hash_tables[t].get(key, [])
                bsize = len(bucket)
                per_table_bucket_sizes.append(bsize)
                if bsize > 0:
                    tables_with_collision += 1
                for idx_pt in bucket:
                    all_candidates.add(idx_pt)

            total_candidates_no_cap = len(all_candidates)

            # C-cap 적용한 후보 수 & 최종 결과
            candidates_capped = set()
            for t in range(index.T):
                key = index._hash_vector(q, t)
                bucket = index.hash_tables[t].get(key, [])
                for idx_pt in bucket:
                    candidates_capped.add(idx_pt)
                    if len(candidates_capped) >= C:
                        break
                if len(candidates_capped) >= C:
                    break
            total_candidates_capped = len(candidates_capped)

            # 최종 예측
            pred = index.query(q, base, K=K_eval, C=C)
            inter = len(set(pred) & set(gt_topk))

            # L2 거리 계산
            gt_dists = [float(np.linalg.norm(base[idx] - q)) for idx in gt_topk]
            pred_dists = [float(np.linalg.norm(base[idx] - q)) for idx in pred]

            lines.append(f"[Query {qi}]\n")
            lines.append(f"  tables_with_collision: {tables_with_collision} / {index.T}\n")
            lines.append(f"  per_table_bucket_sizes: {per_table_bucket_sizes}\n")
            lines.append(f"  total_candidates_no_cap: {total_candidates_no_cap}\n")
            lines.append(f"  total_candidates_capped(C={C}): {total_candidates_capped}\n")
            lines.append(f"  pred_topK_idx: {pred}\n")
            lines.append(f"  pred_topK_l2:  {pred_dists}\n")
            lines.append(f"  gt_topK_idx:   {gt_topk}\n")
            lines.append(f"  gt_topK_l2:    {gt_dists}\n")
            lines.append(f"  hit@K: {inter} / {K_eval}\n\n")

    with open(log_path, "w") as f:
        f.writelines(lines)

    print("[test] Done.")


# ---------- CLI ----------

def main():
    parser = argparse.ArgumentParser(description="Simple E2LSH (L2) on SIFT1M with logging")

    subparsers = parser.add_subparsers(dest="mode", required=True)

    # train
    p_train = subparsers.add_parser("train", help="Build E2LSH index from base vectors")
    p_train.add_argument("--base", type=str, required=True,
                         help="Path to sift_base.fvecs")
    p_train.add_argument("--base_dir", type=str, required=True,
                         help="Directory where model and train log will be saved")
    p_train.add_argument("--model_name", type=str, required=True,
                         help="Model file name to save under base_dir ('.pkl' auto-added if missing)")
    p_train.add_argument("--B", type=int, required=True,
                         help="Number of hash functions per table (k)")
    p_train.add_argument("--T", type=int, required=True,
                         help="Number of hash tables")
    p_train.add_argument("--W", type=float, default=10.0,
                         help="Bucket width parameter for E2LSH")
    p_train.add_argument("--seed", type=int, default=42,
                         help="Random seed")
    p_train.set_defaults(func=train)

    # test
    p_test = subparsers.add_parser("test", help="Evaluate LSH index on queries")
    p_test.add_argument("--base", type=str, required=True,
                        help="Path to sift_base.fvecs")
    p_test.add_argument("--query", type=str, required=True,
                        help="Path to sift_query.fvecs")
    p_test.add_argument("--gt", type=str, required=True,
                        help="Path to sift_groundtruth.ivecs")
    p_test.add_argument("--model", type=str, required=True,
                        help="Path to LSH model (pickle)")
    p_test.add_argument("--base_dir", type=str, required=True,
                        help="Directory where evaluation log will be saved")
    p_test.add_argument("--K", type=int, required=True,
                        help="Number of neighbors to retrieve (K in K-recall@K)")
    p_test.add_argument("--C", type=int, default=1000,
                        help="Max number of candidates per query")
    p_test.add_argument("--inspect_queries", type=int, default=5,
                        help="Number of random queries to log detailed collision/candidate info for")
    p_test.set_defaults(func=test)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
