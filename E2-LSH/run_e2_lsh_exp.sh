#!/bin/bash

BASE=../sift1M/sift_base.fvecs
QUERY=../sift1M/sift_query.fvecs
GT=../sift1M/sift_groundtruth.ivecs

K=10        # global
SEED=42     # global

run_exp () {
  EXP_NAME=$1
  B=$2
  T=$3
  W=$4
  C=$5

  TRAIN_DIR="./result_train/${EXP_NAME}"
  TEST_DIR="./result_test/${EXP_NAME}"
  MODEL_NAME="e2lsh_B${B}_T${T}_W${W}_seed${SEED}"
  MODEL_PATH="${TRAIN_DIR}/${MODEL_NAME}.pkl"

  echo "============================="
  echo "[${EXP_NAME}] B=${B}, T=${T}, W=${W}, C=${C}"
  echo "============================="

  mkdir -p "${TRAIN_DIR}" "${TEST_DIR}"

  # train
  python e2_lsh.py train \
    --base "${BASE}" \
    --base_dir "${TRAIN_DIR}" \
    --model_name "${MODEL_NAME}" \
    --B "${B}" \
    --T "${T}" \
    --W "${W}" \
    --seed "${SEED}"

  # test
  python e2_lsh.py test \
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

run_exp exp0   4   1   10     1000
run_exp exp1   4   1   100    1000
run_exp exp2   4   1   250    1000
run_exp exp3   4   1   500    1000
run_exp exp4   4   1   1000   1000
run_exp exp5   4   1   2500   1000
run_exp exp6   4   1   5000   1000
run_exp exp7   4   1   10000  1000

run_exp exp8   8   1   10     1000
run_exp exp9   8   1   100    1000
run_exp exp10  8   1   250    1000
run_exp exp11  8   1   500    1000
run_exp exp12  8   1   1000   1000
run_exp exp13  8   1   2500   1000
run_exp exp14  8   1   5000   1000
run_exp exp15  8   1   10000  1000

run_exp exp16  16  1   10     1000
run_exp exp17  16  1   100    1000
run_exp exp18  16  1   250    1000
run_exp exp19  16  1   500    1000
run_exp exp20  16  1   1000   1000
run_exp exp21  16  1   2500   1000
run_exp exp22  16  1   5000   1000
run_exp exp23  16  1   10000  1000

run_exp exp24  32  1   10     1000
run_exp exp25  32  1   100    1000
run_exp exp26  32  1   250    1000
run_exp exp27  32  1   500    1000
run_exp exp28  32  1   1000   1000
run_exp exp29  32  1   2500   1000
run_exp exp30  32  1   5000   1000
run_exp exp31  32  1   10000  1000

run_exp exp32  64  1   10     1000
run_exp exp33  64  1   100    1000
run_exp exp34  64  1   250    1000
run_exp exp35  64  1   500    1000
run_exp exp36  64  1   1000   1000
run_exp exp37  64  1   2500   1000
run_exp exp38  64  1   5000   1000
run_exp exp39  64  1   10000  1000

run_exp exp40  128 1   10     1000
run_exp exp41  128 1   100    1000
run_exp exp42  128 1   250    1000
run_exp exp43  128 1   500    1000
run_exp exp44  128 1   1000   1000
run_exp exp45  128 1   2500   1000
run_exp exp46  128 1   5000   1000
run_exp exp47  128 1   10000  1000

run_exp exp48  4   2   100    1000
run_exp exp49  4   4   100    1000
run_exp exp50  4   8   100    1000
run_exp exp51  4   12  100    1000

run_exp exp52  4   2   250    1000
run_exp exp53  4   4   250    1000
run_exp exp54  4   8   250    1000
run_exp exp55  4   12  250    1000

run_exp exp56  4   2   250    10000
run_exp exp57  4   4   250    10000
run_exp exp58  4   8   250    10000
run_exp exp59  4   12  250    10000

run_exp exp60  8   2   250    1000
run_exp exp61  8   4   250    1000
run_exp exp62  8   8   250    1000
run_exp exp63  8   12  250    1000
run_exp exp64  8   16  250    1000

run_exp exp65  8   2   500    1000
run_exp exp66  8   4   500    1000
run_exp exp67  8   8   500    1000
run_exp exp68  8   12  500    1000
run_exp exp69  8   16  500    1000

run_exp exp70  8   2   500    10000
run_exp exp71  8   4   500    10000
run_exp exp72  8   8   500    10000
run_exp exp73  8   12  500    10000
run_exp exp74  8   16  500    10000

run_exp exp75  16  4   500    1000
run_exp exp76  16  8   500    1000
run_exp exp77  16  16  500    1000
run_exp exp78  16  24  500    1000

run_exp exp79  16  4   1000   1000
run_exp exp80  16  8   1000   1000
run_exp exp81  16  16  1000   1000
run_exp exp82  16  24  1000   1000

run_exp exp83  16  4   1000   10000
run_exp exp84  16  8   1000   10000
run_exp exp85  16  16  1000   10000
run_exp exp86  16  24  1000   10000

run_exp exp87  32  4   1000   1000
run_exp exp88  32  8   1000   1000
run_exp exp89  32  16  1000   1000
run_exp exp90  32  32  1000   1000

run_exp exp91  32  4   2500   1000
run_exp exp92  32  8   2500   1000
run_exp exp93  32  16  2500   1000
run_exp exp94  32  32  2500   1000

run_exp exp95  32  4   2500   10000
run_exp exp96  32  8   2500   10000
run_exp exp97  32  16  2500   10000
run_exp exp98  32  32  2500   10000

run_exp exp99   64  4   2500   1000
run_exp exp100  64  16  2500   1000
run_exp exp101  64  32  2500   1000
run_exp exp102  64  64  2500   1000

run_exp exp103  64  4   5000   1000
run_exp exp104  64  16  5000   1000
run_exp exp105  64  32  5000   1000
run_exp exp106  64  64  5000   1000

run_exp exp107  64  4   5000   10000
run_exp exp108  64  16  5000   10000
run_exp exp109  64  32  5000   10000
run_exp exp110  64  64  5000   10000

run_exp exp111  128 4   5000   1000
run_exp exp112  128 16  5000   1000
run_exp exp113  128 32  5000   1000
run_exp exp114  128 64  5000   1000

run_exp exp115  128 4   10000  1000
run_exp exp116  128 16  10000  1000
run_exp exp117  128 32  10000  1000
run_exp exp118  128 64  10000  1000

run_exp exp119  128 4   10000  10000
run_exp exp120  128 16  10000  10000
run_exp exp121  128 32  10000  10000
run_exp exp122  128 64  10000  10000
