# pick-place-v3: preference accuracy vs ground truth (acc_true), mean ± s.e. over unseen users


## low heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.736 ± 0.017 | 0.772 ± 0.014 | 0.810 ± 0.009 | 0.871 ± 0.004 | 0.885 ± 0.005 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.725 ± 0.017 | 0.768 ± 0.014 | 0.809 ± 0.009 | 0.870 ± 0.004 | 0.885 ± 0.005 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.860 ± 0.011 |  |  |  |  |  |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.681 ± 0.020 | 0.757 ± 0.015 | 0.816 ± 0.010 | 0.898 ± 0.004 | 0.916 ± 0.006 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.747 ± 0.021 | 0.793 ± 0.015 | 0.839 ± 0.010 | 0.905 ± 0.004 | 0.921 ± 0.006 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.738 ± 0.021 | 0.790 ± 0.015 | 0.838 ± 0.010 | 0.905 ± 0.004 | 0.921 ± 0.006 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.882 ± 0.013 |  |  |  |  |  |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.020 | 0.757 ± 0.015 | 0.816 ± 0.010 | 0.898 ± 0.004 | 0.916 ± 0.006 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.749 ± 0.019 | 0.793 ± 0.012 | 0.825 ± 0.008 | 0.880 ± 0.004 | 0.895 ± 0.005 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.738 ± 0.019 | 0.789 ± 0.012 | 0.824 ± 0.008 | 0.880 ± 0.004 | 0.895 ± 0.005 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | population |  | 0.866 ± 0.011 |  |  |  |  |  |
| pick-place-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.020 | 0.757 ± 0.015 | 0.816 ± 0.010 | 0.898 ± 0.004 | 0.916 ± 0.006 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.708 ± 0.015 | 0.732 ± 0.015 | 0.752 ± 0.011 | 0.778 ± 0.008 | 0.792 ± 0.007 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.855 ± 0.010 |  |  |  |  |  |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.691 ± 0.015 | 0.726 ± 0.015 | 0.750 ± 0.011 | 0.778 ± 0.008 | 0.791 ± 0.007 |

## medium heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.755 ± 0.012 | 0.790 ± 0.014 | 0.821 ± 0.010 | 0.862 ± 0.006 | 0.885 ± 0.004 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.750 ± 0.012 | 0.789 ± 0.014 | 0.821 ± 0.010 | 0.862 ± 0.006 | 0.885 ± 0.004 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.757 ± 0.008 |  |  |  |  |  |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.740 ± 0.017 | 0.800 ± 0.017 | 0.834 ± 0.012 | 0.900 ± 0.007 | 0.928 ± 0.005 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.781 ± 0.014 | 0.820 ± 0.014 | 0.858 ± 0.010 | 0.905 ± 0.008 | 0.931 ± 0.005 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.776 ± 0.014 | 0.819 ± 0.014 | 0.858 ± 0.010 | 0.905 ± 0.008 | 0.931 ± 0.005 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.757 ± 0.006 |  |  |  |  |  |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.740 ± 0.017 | 0.800 ± 0.017 | 0.834 ± 0.012 | 0.900 ± 0.007 | 0.928 ± 0.005 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.759 ± 0.011 | 0.798 ± 0.013 | 0.829 ± 0.010 | 0.869 ± 0.007 | 0.892 ± 0.005 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.753 ± 0.011 | 0.796 ± 0.014 | 0.829 ± 0.010 | 0.869 ± 0.007 | 0.892 ± 0.005 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | population |  | 0.755 ± 0.006 |  |  |  |  |  |
| pick-place-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.740 ± 0.017 | 0.800 ± 0.017 | 0.834 ± 0.012 | 0.900 ± 0.007 | 0.928 ± 0.005 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.674 ± 0.007 | 0.697 ± 0.008 | 0.723 ± 0.010 | 0.768 ± 0.007 | 0.790 ± 0.006 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.750 ± 0.005 |  |  |  |  |  |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.665 ± 0.007 | 0.693 ± 0.008 | 0.722 ± 0.010 | 0.767 ± 0.007 | 0.790 ± 0.006 |

## high heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.701 ± 0.019 | 0.757 ± 0.015 | 0.815 ± 0.010 | 0.859 ± 0.007 | 0.874 ± 0.007 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.698 ± 0.019 | 0.756 ± 0.015 | 0.815 ± 0.010 | 0.859 ± 0.007 | 0.874 ± 0.007 |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.583 ± 0.034 |  |  |  |  |  |
| pick-place-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.699 ± 0.016 | 0.767 ± 0.012 | 0.835 ± 0.012 | 0.898 ± 0.007 | 0.925 ± 0.006 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.697 ± 0.018 | 0.779 ± 0.013 | 0.851 ± 0.009 | 0.904 ± 0.007 | 0.925 ± 0.006 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.697 ± 0.018 | 0.779 ± 0.013 | 0.851 ± 0.009 | 0.905 ± 0.007 | 0.926 ± 0.006 |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.579 ± 0.034 |  |  |  |  |  |
| pick-place-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.699 ± 0.016 | 0.767 ± 0.012 | 0.835 ± 0.012 | 0.898 ± 0.007 | 0.925 ± 0.006 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.693 ± 0.020 | 0.758 ± 0.016 | 0.817 ± 0.011 | 0.861 ± 0.010 | 0.880 ± 0.008 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.692 ± 0.020 | 0.758 ± 0.016 | 0.816 ± 0.011 | 0.861 ± 0.010 | 0.880 ± 0.008 |
| pick-place-v3_K16_transformer_seed0 | 0.1 | population |  | 0.580 ± 0.034 |  |  |  |  |  |
| pick-place-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.699 ± 0.016 | 0.767 ± 0.012 | 0.835 ± 0.012 | 0.898 ± 0.007 | 0.925 ± 0.006 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.615 ± 0.013 | 0.658 ± 0.008 | 0.699 ± 0.007 | 0.747 ± 0.006 | 0.777 ± 0.006 |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.580 ± 0.033 |  |  |  |  |  |
| pick-place-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.610 ± 0.013 | 0.657 ± 0.008 | 0.699 ± 0.007 | 0.747 ± 0.006 | 0.777 ± 0.006 |
