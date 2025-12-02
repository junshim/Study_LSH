#!/bin/bash

BASE=../sift1M/sift_base.fvecs
QUERY=../sift1M/sift_query.fvecs
GT=../sift1M/sift_groundtruth.ivecs

K=10
C=1000
SEED=42

BS=(4 8 16 32 64 128)

EXP_ID=0

for B in "${BS[@]}"; do
  EXP_NAME="exp${EXP_ID}"
  TRAIN_DIR="./result_train/${EXP_NAME}"
  TEST_DIR="./result_test/${EXP_NAME}"
  MODEL_NAME="srp_B${B}_T1_seed${SEED}"
  MODEL_PATH="${TRAIN_DIR}/${MODEL_NAME}.pkl"

  echo "============================="
  echo "[${EXP_NAME}] (SRP) B=${B}, T=1, C=${C}"
  echo "============================="

  mkdir -p "${TRAIN_DIR}" "${TEST_DIR}"

  # train
  python srp_lsh.py train \
    --base "${BASE}" \
    --base_dir "${TRAIN_DIR}" \
    --model_name "${MODEL_NAME}" \
    --B "${B}" \
    --T 1 \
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

  EXP_ID=$((EXP_ID + 1))
  echo
done
