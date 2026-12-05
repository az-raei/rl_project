# pick-place-v3: reward recovery: Spearman(w.phi, v.psi) on test segments, mean ± s.e. over unseen users


## low heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.599 ± 0.043 | 0.700 ± 0.032 | 0.785 ± 0.019 | 0.897 ± 0.007 | 0.918 ± 0.008 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.574 ± 0.043 | 0.691 ± 0.031 | 0.783 ± 0.019 | 0.896 ± 0.007 | 0.918 ± 0.008 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.879 ± 0.019 |  |  |  |  |  |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.474 ± 0.050 | 0.663 ± 0.036 | 0.786 ± 0.023 | 0.924 ± 0.006 | 0.947 ± 0.008 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.620 ± 0.051 | 0.734 ± 0.036 | 0.827 ± 0.020 | 0.932 ± 0.007 | 0.951 ± 0.009 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.602 ± 0.051 | 0.728 ± 0.036 | 0.826 ± 0.020 | 0.933 ± 0.007 | 0.951 ± 0.009 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.902 ± 0.019 |  |  |  |  |  |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.474 ± 0.050 | 0.663 ± 0.036 | 0.786 ± 0.023 | 0.924 ± 0.006 | 0.947 ± 0.008 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.624 ± 0.046 | 0.747 ± 0.026 | 0.811 ± 0.016 | 0.907 ± 0.007 | 0.928 ± 0.008 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.598 ± 0.046 | 0.740 ± 0.025 | 0.809 ± 0.016 | 0.907 ± 0.007 | 0.929 ± 0.008 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | population |  | 0.887 ± 0.017 |  |  |  |  |  |
| pick-place-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.474 ± 0.050 | 0.663 ± 0.036 | 0.786 ± 0.023 | 0.924 ± 0.006 | 0.947 ± 0.008 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.543 ± 0.038 | 0.611 ± 0.037 | 0.668 ± 0.027 | 0.735 ± 0.017 | 0.763 ± 0.015 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.873 ± 0.017 |  |  |  |  |  |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.501 ± 0.038 | 0.597 ± 0.037 | 0.664 ± 0.028 | 0.733 ± 0.017 | 0.762 ± 0.015 |

## medium heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.659 ± 0.028 | 0.743 ± 0.030 | 0.813 ± 0.020 | 0.889 ± 0.010 | 0.921 ± 0.006 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.644 ± 0.029 | 0.739 ± 0.031 | 0.812 ± 0.020 | 0.889 ± 0.010 | 0.921 ± 0.006 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.689 ± 0.019 |  |  |  |  |  |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.618 ± 0.039 | 0.750 ± 0.037 | 0.825 ± 0.025 | 0.929 ± 0.011 | 0.964 ± 0.005 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.707 ± 0.030 | 0.790 ± 0.028 | 0.868 ± 0.019 | 0.936 ± 0.010 | 0.965 ± 0.005 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.696 ± 0.031 | 0.788 ± 0.028 | 0.868 ± 0.019 | 0.936 ± 0.010 | 0.965 ± 0.005 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.693 ± 0.011 |  |  |  |  |  |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.618 ± 0.039 | 0.750 ± 0.037 | 0.825 ± 0.025 | 0.929 ± 0.011 | 0.964 ± 0.005 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.669 ± 0.025 | 0.756 ± 0.029 | 0.825 ± 0.020 | 0.897 ± 0.010 | 0.930 ± 0.006 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.655 ± 0.026 | 0.752 ± 0.030 | 0.824 ± 0.021 | 0.897 ± 0.010 | 0.930 ± 0.006 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | population |  | 0.688 ± 0.015 |  |  |  |  |  |
| pick-place-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.618 ± 0.039 | 0.750 ± 0.037 | 0.825 ± 0.025 | 0.929 ± 0.011 | 0.964 ± 0.005 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.488 ± 0.018 | 0.551 ± 0.020 | 0.617 ± 0.024 | 0.718 ± 0.016 | 0.764 ± 0.011 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.681 ± 0.013 |  |  |  |  |  |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.463 ± 0.020 | 0.541 ± 0.021 | 0.614 ± 0.024 | 0.718 ± 0.016 | 0.764 ± 0.011 |

## high heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.523 ± 0.047 | 0.659 ± 0.035 | 0.793 ± 0.020 | 0.879 ± 0.012 | 0.902 ± 0.010 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.518 ± 0.047 | 0.658 ± 0.035 | 0.794 ± 0.019 | 0.879 ± 0.012 | 0.902 ± 0.010 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.240 ± 0.095 |  |  |  |  |  |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.517 ± 0.041 | 0.675 ± 0.027 | 0.817 ± 0.021 | 0.926 ± 0.010 | 0.955 ± 0.008 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.509 ± 0.043 | 0.700 ± 0.028 | 0.849 ± 0.017 | 0.934 ± 0.010 | 0.956 ± 0.008 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.506 ± 0.043 | 0.699 ± 0.029 | 0.849 ± 0.017 | 0.934 ± 0.010 | 0.956 ± 0.008 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.233 ± 0.093 |  |  |  |  |  |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.517 ± 0.041 | 0.675 ± 0.027 | 0.817 ± 0.021 | 0.926 ± 0.010 | 0.955 ± 0.008 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.500 ± 0.051 | 0.663 ± 0.035 | 0.794 ± 0.023 | 0.880 ± 0.017 | 0.908 ± 0.013 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.495 ± 0.050 | 0.662 ± 0.035 | 0.793 ± 0.023 | 0.880 ± 0.017 | 0.908 ± 0.013 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | population |  | 0.234 ± 0.094 |  |  |  |  |  |
| pick-place-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.517 ± 0.041 | 0.675 ± 0.027 | 0.817 ± 0.021 | 0.926 ± 0.010 | 0.955 ± 0.008 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.328 ± 0.039 | 0.450 ± 0.023 | 0.557 ± 0.019 | 0.674 ± 0.013 | 0.738 ± 0.012 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.236 ± 0.091 |  |  |  |  |  |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.317 ± 0.039 | 0.446 ± 0.023 | 0.555 ± 0.019 | 0.673 ± 0.013 | 0.738 ± 0.012 |
