#!/usr/bin/env python3
import argparse
import time
import pickle
import os
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np


# ---------- I/O: fvecs / ivecs ----------

def read_fvecs(path: str) -> np.ndarray:
    """
    Read .fvecs file into float32 array of shape (N, d).
    fvecs format: [int32 d][float32 x0..x{d-1}] repeated.
    """
    x = np.fromfile(path, dtype='int32')
    if x.size == 0:
        raise ValueError(f"Empty fvecs file: {path}")
    d = x[0]
    if x.size % (d + 1) != 0:
        raise ValueError(f"File {path} seems corrupted: size not divisible by (d+1)")
    x = x.reshape(-1, d + 1)
    # reinterpret data part as float32 (bitwise view, not numeric cast)
    return x[:, 1:].view('float32')


def read_ivecs(path: str) -> np.ndarray:
    """
    Read .ivecs file into int32 array of shape (N, d).
    ivecs format: [int32 d][int32 x0..x{d-1}] repeated.
    """
    x = np.fromfile(path, dtype='int32')
    if x.size == 0:
        raise ValueError(f"Empty ivecs file: {path}")
    d = x[0]
    if x.size % (d + 1) != 0:
        raise ValueError(f"File {path} seems corrupted: size not divisible by (d+1)")
    x = x.reshape(-1, d + 1)
    return x[:, 1:]


# ---------- SRP-based LSH ----------

@dataclass
class LSHModel:
    """
    SRP LSH model:
    - projections: shape (T, B, d) Gaussian vectors
    - hash_tables: list length T, each is dict[int, List[int]] (bucket -> indices in base)
    - dim: original vector dimension
    - num_points: number of base vectors
    - params: dict for meta-info
    """
    projections: np.ndarray  # (T, B, d)
    hash_tables: List[Dict[int, List[int]]]
    dim: int
    num_points: int
    params: Dict[str, Any]


class LSHIndex:
    def __init__(self,
                 B: int,
                 T: int,
                 dim: int,
                 seed: int = 42):
        """
        Simple SRP (random hyperplane) LSH.

        :param B: bits per table (hash functions per table)
        :param T: number of tables
        :param dim: vector dimension (e.g., 128 for SIFT)
        :param seed: random seed for reproducibility
        """
        self.B = B
        self.T = T
        self.dim = dim
        self.rng = np.random.RandomState(seed)

        # Gaussian random hyperplanes: (T, B, d)
        self.projections = self.rng.randn(T, B, dim).astype('float32')

        # hash tables: one dict per table
        self.hash_tables: List[Dict[int, List[int]]] = [
            {} for _ in range(T)
        ]

    @staticmethod
    def _bits_to_int(bits: np.ndarray) -> int:
        """
        Convert boolean array of bits (length B) to integer key.
        bits[0] is the MSB.
        """
        key = 0
        for b in bits:
            key = (key << 1) | int(b)
        return key

    def _hash_vector(self, x: np.ndarray, table_id: int) -> int:
        """
        Compute SRP hash code (integer) for a single vector x for one table.
        """
        proj = self.projections[table_id] @ x  # (B,)
        bits = proj >= 0  # boolean
        return self._bits_to_int(bits)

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
            projections=self.projections,
            hash_tables=self.hash_tables,
            dim=self.dim,
            num_points=num_points,
            params={
                "B": self.B,
                "T": self.T,
            },
        )

    @staticmethod
    def from_model(model: LSHModel) -> "LSHIndex":
        B = model.params["B"]
        T = model.params["T"]
        dim = model.dim
        index = LSHIndex(B=B, T=T, dim=dim, seed=0)  # seed irrelevant when restoring
        index.projections = model.projections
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

    print(f"[train] Building LSH index: B={args.B} bits, T={args.T} tables, seed={args.seed}")
    index = LSHIndex(B=args.B, T=args.T, dim=d, seed=args.seed)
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
    lines.append(f"B (bits per table): {args.B}\n")
    lines.append(f"T (num tables): {args.T}\n")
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
    print(f"B = {args.B}, T = {args.T}, N = {N}")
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

            pred = index.query(q, base, K=K_eval, C=C)
            inter = len(set(pred) & set(gt_topk))

            lines.append(f"[Query {qi}]\n")
            lines.append(f"  tables_with_collision: {tables_with_collision} / {index.T}\n")
            lines.append(f"  per_table_bucket_sizes: {per_table_bucket_sizes}\n")
            lines.append(f"  total_candidates_no_cap: {total_candidates_no_cap}\n")
            lines.append(f"  total_candidates_capped(C={C}): {total_candidates_capped}\n")
            lines.append(f"  pred_topK: {pred}\n")
            lines.append(f"  gt_topK:   {gt_topk}\n")
            lines.append(f"  hit@K: {inter} / {K_eval}\n\n")

    with open(log_path, "w") as f:
        f.writelines(lines)

    print("[test] Done.")


# ---------- CLI ----------

def main():
    parser = argparse.ArgumentParser(description="Simple SRP-based LSH on SIFT1M with logging")

    subparsers = parser.add_subparsers(dest="mode", required=True)

    # train
    p_train = subparsers.add_parser("train", help="Build LSH index from base vectors")
    p_train.add_argument("--base", type=str, required=True,
                         help="Path to sift_base.fvecs")
    p_train.add_argument("--base_dir", type=str, required=True,
                         help="Directory where model and train log will be saved")
    p_train.add_argument("--model_name", type=str, required=True,
                         help="Model file name to save under base_dir ('.pkl' auto-added if missing)")
    p_train.add_argument("--B", type=int, required=True,
                         help="Number of hash bits per table")
    p_train.add_argument("--T", type=int, required=True,
                         help="Number of hash tables")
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
