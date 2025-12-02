# train
## run example
python srp_lsh.py train \
  --base /data/sift/sift_base.fvecs \
  --base_dir /logs/lsh_exp1 \
  --model_name lsh_B12_T10_seed42 \
  --B 12 \
  --T 10 \
  --seed 42

## output example
-> /logs/lsh_exp1/lsh_B12_T10_seed42.pkl
-> /logs/lsh_exp1/lsh_B12_T10_seed42.pkl.train.log

# test
## run example
python srp_lsh.py test \
  --base /data/sift/sift_base.fvecs \
  --query /data/sift/sift_query.fvecs \
  --gt /data/sift/sift_groundtruth.ivecs \
  --model /logs/lsh_exp1/lsh_B12_T10_seed42.pkl \
  --base_dir /logs/lsh_exp1 \
  --K 10 \
  --C 1000 \
  --inspect_queries 5

## output example
-> /logs/lsh_exp1/eval_lsh_B12_T10_seed42.pkl_K10_C1000.log

# Parameter Setting Guide (if data uniform distribution)
1) bucket_size ≪ C / T  
2) bucket_size ≈ N / 2^B  
3) choose B so that N / 2^B ≪ C / T

# download data
## sift1M
wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz