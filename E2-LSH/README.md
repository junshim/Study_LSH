# train
## run example
python e2_lsh.py train \
  --base /data/sift/sift_base.fvecs \
  --base_dir /logs/e2lsh_exp1 \
  --model_name e2lsh_B12_T10_W1000_seed42 \
  --B 12 \
  --T 10 \
  --W 1000 \
  --seed 42

## output example
-> /logs/e2lsh_exp1/e2lsh_B12_T10_W1000_seed42.pkl  
-> /logs/e2lsh_exp1/e2lsh_B12_T10_W1000_seed42.pkl.train.log

# test
## run example
python e2_lsh.py test \
  --base /data/sift/sift_base.fvecs \
  --query /data/sift/sift_query.fvecs \
  --gt /data/sift/sift_groundtruth.ivecs \
  --model /logs/e2lsh_exp1/e2lsh_B12_T10_W1000_seed42.pkl \
  --base_dir /logs/e2lsh_exp1 \
  --K 10 \
  --C 1000 \
  --inspect_queries 5

## output example
-> /logs/e2lsh_exp1/eval_e2lsh_B12_T10_W1000_seed42.pkl_K10_C1000.log

## output example
-> /logs/lsh_exp1/eval_lsh_B12_T10_seed42.pkl_K10_C1000.log

# exp setting list
| Exp   | B   | T | W     | C    |
| ----- | --- | - | ----- | ---- |
| exp0  | 4   | 1 | 10    | 1000 | 
| exp1  | 4   | 1 | 100   | 1000 |
| exp2  | 4   | 1 | 250   | 1000 |
| exp3  | 4   | 1 | 500   | 1000 |
| exp4  | 4   | 1 | 1000  | 1000 |
| exp5  | 4   | 1 | 2500  | 1000 |
| exp6  | 4   | 1 | 5000  | 1000 |
| exp7  | 4   | 1 | 10000 | 1000 |
| exp8  | 8   | 1 | 10    | 1000 |
| exp9  | 8   | 1 | 100   | 1000 |
| exp10 | 8   | 1 | 250   | 1000 |
| exp11 | 8   | 1 | 500   | 1000 |
| exp12 | 8   | 1 | 1000  | 1000 |
| exp13 | 8   | 1 | 2500  | 1000 |
| exp14 | 8   | 1 | 5000  | 1000 |
| exp15 | 8   | 1 | 10000 | 1000 |
| exp16 | 16  | 1 | 10    | 1000 |
| exp17 | 16  | 1 | 100   | 1000 |
| exp18 | 16  | 1 | 250   | 1000 |
| exp19 | 16  | 1 | 500   | 1000 |
| exp20 | 16  | 1 | 1000  | 1000 |
| exp21 | 16  | 1 | 2500  | 1000 |
| exp22 | 16  | 1 | 5000  | 1000 |
| exp23 | 16  | 1 | 10000 | 1000 |
| exp24 | 32  | 1 | 10    | 1000 |
| exp25 | 32  | 1 | 100   | 1000 |
| exp26 | 32  | 1 | 250   | 1000 |
| exp27 | 32  | 1 | 500   | 1000 |
| exp28 | 32  | 1 | 1000  | 1000 |
| exp29 | 32  | 1 | 2500  | 1000 |
| exp30 | 32  | 1 | 5000  | 1000 |
| exp31 | 32  | 1 | 10000 | 1000 |
| exp32 | 64  | 1 | 10    | 1000 |
| exp33 | 64  | 1 | 100   | 1000 |
| exp34 | 64  | 1 | 250   | 1000 |
| exp35 | 64  | 1 | 500   | 1000 |
| exp36 | 64  | 1 | 1000  | 1000 |
| exp37 | 64  | 1 | 2500  | 1000 |
| exp38 | 64  | 1 | 5000  | 1000 |
| exp39 | 64  | 1 | 10000 | 1000 |
| exp40 | 128 | 1 | 10    | 1000 |
| exp41 | 128 | 1 | 100   | 1000 |
| exp42 | 128 | 1 | 250   | 1000 |
| exp43 | 128 | 1 | 500   | 1000 |
| exp44 | 128 | 1 | 1000  | 1000 |
| exp45 | 128 | 1 | 2500  | 1000 |
| exp46 | 128 | 1 | 5000  | 1000 |
| exp47 | 128 | 1 | 10000 | 1000 |
| exp48 | 4 | 1 | 100 | 1000 |
| exp49 | 4 | 2 | 100 | 1000 |
| exp50 | 4 | 3 | 100 | 1000 |
| exp51 | 4 | 4 | 100 | 1000 |

# download data
wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz