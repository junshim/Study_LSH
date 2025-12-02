#!/bin/bash

BASE=../sift1M/sift_base.fvecs
QUERY=../sift1M/sift_query.fvecs
GT=../sift1M/sift_groundtruth.ivecs

K=10
SEED=42

run_exp () {
  EXP_NAME=$1
  B=$2
  T=$3
  C=$4   # 후보 개수 cap

  TRAIN_DIR="./result_train/${EXP_NAME}"
  TEST_DIR="./result_test/${EXP_NAME}"
  MODEL_NAME="srp_B${B}_T${T}_C${C}_seed${SEED}"
  MODEL_PATH="${TRAIN_DIR}/${MODEL_NAME}.pkl"

  echo "============================="
  echo "[${EXP_NAME}] (SRP) B=${B}, T=${T}, C=${C}"
  echo "============================="

  mkdir -p "${TRAIN_DIR}" "${TEST_DIR}"

  # train (SRP는 W 인자 없음)
  python srp_lsh.py train \
    --base "${BASE}" \
    --base_dir "${TRAIN_DIR}" \
    --model_name "${MODEL_NAME}" \
    --B "${B}" \
    --T "${T}" \
    --seed "${SEED}"

  # test
  python srp_lsh.py test \
    --base "${BASE}" \
    --query "${QUERY}" \
    --gt "${GT}" \
    --model "${MODEL_PATH}" \
    --base_dir "${TEST_DIR}" \
    --K "${K}" \
    --C "${C}" \
    --inspect_queries 10

  echo
}

run_exp exp0 4 1  1000
run_exp exp1 8 1  1000
run_exp exp2 16 1  1000
run_exp exp3 32 1 1000
run_exp exp4 64 1 1000
run_exp exp5 128 1 1000

# ---- B=16, C=1000 ----
run_exp exp6  16 2  1000
run_exp exp7  16 4  1000
run_exp exp8  16 8  1000
run_exp exp9  16 16 1000
run_exp exp10 16 24 1000

# ---- B=16, C=10000 ----
run_exp exp11 16 2  10000
run_exp exp12 16 4  10000
run_exp exp13 16 8  10000
run_exp exp14 16 16 10000
run_exp exp15 16 24 10000

# ---- B=32, C=1000 ----
run_exp exp16 32 4  1000
run_exp exp17 32 8  1000
run_exp exp18 32 16 1000
run_exp exp19 32 32 1000
run_exp exp20 32 48 1000

# ---- B=32, C=10000 ----
run_exp exp21 32 4  10000
run_exp exp22 32 8  10000
run_exp exp23 32 16 10000
run_exp exp24 32 32 10000
run_exp exp25 32 48 10000

# ---- B=64, C=1000 ----
run_exp exp26 64 4  1000
run_exp exp27 64 8  1000
run_exp exp28 64 16 1000
run_exp exp29 64 32 1000
run_exp exp30 64 64 1000

# ---- B=64, C=10000 ----
run_exp exp31 64 4  10000
run_exp exp32 64 8  10000
run_exp exp33 64 16 10000
run_exp exp34 64 32 10000
run_exp exp35 64 64 10000
