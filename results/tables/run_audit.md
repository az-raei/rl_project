# Run audit

## 1. Data files (hashes + modification times)

| file | sha1 | modified |
|---|---|---|
| data\raw\reach-v3.npz | 581beba52c | 2026-11-06 20:45 |
| data\trajectories\reach-v3_segments.npz | de0960615b | 2026-11-06 20:56 |
| data\trajectories\reach-v3_norm.json | ea571b46a0 | 2026-11-06 20:56 |
| data\pairs\reach-v3_pairs.npz | 494b8dac4a | 2026-11-07 22:23 |
| data\users\reach-v3_users.npz | 03fc602430 | 2026-11-06 20:56 |
| data\users\reach-v3_labels.npz | f94358c82c | 2026-11-06 20:56 |
| data\raw\pick-place-v3.npz | 1768e245ee | 2026-11-06 20:50 |
| data\trajectories\pick-place-v3_segments.npz | 913aa4fbf5 | 2026-11-06 20:56 |
| data\trajectories\pick-place-v3_norm.json | 105a3c259e | 2026-11-06 20:56 |
| data\pairs\pick-place-v3_pairs.npz | 6b7ed7bfcc | 2026-11-07 22:23 |
| data\users\pick-place-v3_users.npz | 3e7dd3256c | 2026-11-06 20:56 |
| data\users\pick-place-v3_labels.npz | dbd5fa548b | 2026-11-06 20:56 |

## 2. Checkpoints versus the seed-0 run of the same family

| run | status | best val | last step / cap | stopped early | early_stop_patience | weights | data newer than ckpt |
|---|---|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64 | reference | 0.782 | 4000 / 4000 | no | 3 | adab0af3b8 | no |
| pick-place-v3_K16_statsmlp_seed0 | reference | 0.791 | 4000 / 4000 | no | 3 | 7a3b46bd74 | no |
| pick-place-v3_K16_transformer_seed0 | reference | 0.782 | 4000 / 4000 | no | 3 | 0aa7cf92ce | no |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | reference | 0.761 | 4000 / 4000 | no | 3 | 41646f1375 | no |
| reach-v3_K16_gru_seed0 | reference | 0.786 | 4000 / 4000 | no | 3 | 8a00886cdc | no |
| reach-v3_K16_mlp_seed0 | reference | 0.770 | 4000 / 4000 | no | 3 | 6e04b0524e | no |
| reach-v3_K16_prefmmt_seed0_d64 | reference | 0.776 | 4000 / 4000 | no | 3 | 8fa65ba652 | no |
| reach-v3_K16_statsmlp_seed0 | reference | 0.809 | 4000 / 4000 | no | 3 | aacfd5d75e | no |
| reach-v3_K16_statsmlp_seed1 | comparable | 0.808 | 4000 / 4000 | no | 3 | 1b128eac07 | no |
| reach-v3_K16_statsmlp_seed2 | comparable | 0.808 | 4000 / 4000 | no | 3 | 9db2b1534d | no |
| reach-v3_K16_statsmlp_seed3 | comparable | 0.808 | 4000 / 4000 | no | 3 | 17aa53ea65 | no |
| reach-v3_K16_statsmlp_seed4 | comparable | 0.809 | 4000 / 4000 | no | 3 | d634437682 | no |
| reach-v3_K16_transformer_seed0 | reference | 0.776 | 6000 / 6000 | no | 3 | d5dde1d8d4 | YES |
| reach-v3_K16_transformer_seed0_repair | reference | 0.776 | 6000 / 6000 | no | 3 | d5dde1d8d4 | YES |
| reach-v3_K16_transformer_seed1_repair | comparable | 0.777 | 6000 / 6000 | no | 3 | 99c051b628 | no |
| reach-v3_K16_transformer_seed2_repair | comparable | 0.778 | 6000 / 6000 | no | 3 | e20f8ca83e | no |
| reach-v3_K16_transformer_seed3_repair | comparable | 0.780 | 6000 / 6000 | no | 3 | 751cd819e4 | no |
| reach-v3_K16_transformer_seed4_repair | comparable | 0.779 | 6000 / 6000 | no | 3 | 63957ea124 | no |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | reference | 0.766 | 4000 / 4000 | no | 3 | f27e2d5f9e | no |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | comparable | 0.760 | 4000 / 4000 | no | 3 | 4f3c5d73dd | no |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | comparable | 0.769 | 4000 / 4000 | no | 3 | 4a8036021b | no |
| reach-v3_K32_transformer_seed0 | reference | 0.773 | 4000 / 4000 | no | 3 | 069261b70c | no |
| reach-v3_K4_transformer_seed0 | reference | 0.544 | 2 / 2 | no | 3 | 7c2a721ef0 | no |
| reach-v3_K8_transformer_seed0 | reference | 0.766 | 4000 / 4000 | no | 3 | f014f4d63d | no |

**reach-v3_K16_transformer_seed0**: IDENTICAL WEIGHTS to reach-v3_K16_transformer_seed0_repair
**reach-v3_K16_transformer_seed0_repair**: IDENTICAL WEIGHTS to reach-v3_K16_transformer_seed0

## 3. Adaptation provenance (from each *_summary.txt header)

| results file | checkpoint used | pool | test pairs | query seeds | l2 |
|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64_adapt_l20.1_summary.txt | pick-place-v3_K16_prefmmt_seed0_d64.pt | 20000 | 5000 | 5 | 0.1 |
| pick-place-v3_K16_statsmlp_seed0_adapt_l20.1_summary.txt | pick-place-v3_K16_statsmlp_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| pick-place-v3_K16_transformer_seed0_adapt_l20.1_summary.txt | pick-place-v3_K16_transformer_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64_adapt_l20.1_summary.txt | pick-place-v3_K1_prefmmt_pooled_seed0_d64.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_gru_seed0_adapt_l20.1_summary.txt | reach-v3_K16_gru_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_mlp_seed0_adapt_l20.1_summary.txt | reach-v3_K16_mlp_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_prefmmt_seed0_d64_adapt_l20.1_summary.txt | reach-v3_K16_prefmmt_seed0_d64.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_statsmlp_seed0_adapt_l20.1_summary.txt | reach-v3_K16_statsmlp_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_statsmlp_seed1_adapt_l20.1_summary.txt | reach-v3_K16_statsmlp_seed1.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_statsmlp_seed2_adapt_l20.1_summary.txt | reach-v3_K16_statsmlp_seed2.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_statsmlp_seed3_adapt_l20.1_summary.txt | reach-v3_K16_statsmlp_seed3.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_statsmlp_seed4_adapt_l20.1_summary.txt | reach-v3_K16_statsmlp_seed4.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_transformer_seed0_adapt_l20.1_summary.txt | reach-v3_K16_transformer_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_transformer_seed0_adapt_l2100_summary.txt | reach-v3_K16_transformer_seed0.pt | 20000 | 5000 | 5 | 100 |
| reach-v3_K16_transformer_seed0_adapt_l210_summary.txt | reach-v3_K16_transformer_seed0.pt | 20000 | 5000 | 5 | 10 |
| reach-v3_K16_transformer_seed0_adapt_l21_summary.txt | reach-v3_K16_transformer_seed0.pt | 20000 | 5000 | 5 | 1 |
| reach-v3_K16_transformer_seed0_repair_adapt_l20.1_summary.txt | reach-v3_K16_transformer_seed0_repair.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_transformer_seed1_repair_adapt_l20.1_summary.txt | reach-v3_K16_transformer_seed1_repair.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_transformer_seed2_repair_adapt_l20.1_summary.txt | reach-v3_K16_transformer_seed2_repair.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_transformer_seed3_repair_adapt_l20.1_summary.txt | reach-v3_K16_transformer_seed3_repair.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K16_transformer_seed4_repair_adapt_l20.1_summary.txt | reach-v3_K16_transformer_seed4_repair.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K1_prefmmt_pooled_seed0_d64_adapt_l20.1_summary.txt | reach-v3_K1_prefmmt_pooled_seed0_d64.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K1_prefmmt_pooled_seed1_d64_adapt_l20.1_summary.txt | reach-v3_K1_prefmmt_pooled_seed1_d64.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K1_prefmmt_pooled_seed2_d64_adapt_l20.1_summary.txt | reach-v3_K1_prefmmt_pooled_seed2_d64.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K32_transformer_seed0_adapt_l20.1_summary.txt | reach-v3_K32_transformer_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K4_transformer_seed0_adapt_l20.1_summary.txt | reach-v3_K4_transformer_seed0.pt | 20000 | 5000 | 5 | 0.1 |
| reach-v3_K8_transformer_seed0_adapt_l20.1_summary.txt | reach-v3_K8_transformer_seed0.pt | 20000 | 5000 | 5 | 0.1 |

## 4. Same users and test pairs in every adaptation CSV? (label-noise ceilings)

All CSVs report identical per-user ceilings: same users, same test pairs.

## 5. Reading this
- reference = the seed-0 run of the family; `comparable` = only the seed differs.
- 'data newer than ckpt = YES' means a data file was rewritten after that checkpoint was trained: re-check it.
- an `<absent>` setting means the run was trained by an older version of the code without that setting.
