# reach-v3: variability across training seeds (mean ± s.d. over seeds; each seed averaged over unseen users)


## preference accuracy vs ground truth (acc_true)

| run | l2 | method | strategy | group | seeds | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_pop_prior | random | high | 5 |  | 0.719 ± 0.007 | 0.794 ± 0.011 | 0.851 ± 0.006 | 0.901 ± 0.002 | 0.925 ± 0.003 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_pop_prior | random | low | 5 |  | 0.834 ± 0.017 | 0.856 ± 0.017 | 0.885 ± 0.008 | 0.918 ± 0.003 | 0.936 ± 0.005 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_pop_prior | random | medium | 5 |  | 0.795 ± 0.008 | 0.829 ± 0.007 | 0.874 ± 0.002 | 0.909 ± 0.006 | 0.931 ± 0.002 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_zero_prior | random | high | 5 |  | 0.718 ± 0.007 | 0.793 ± 0.011 | 0.851 ± 0.006 | 0.901 ± 0.002 | 0.925 ± 0.003 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_zero_prior | random | low | 5 |  | 0.827 ± 0.018 | 0.853 ± 0.017 | 0.885 ± 0.008 | 0.917 ± 0.003 | 0.936 ± 0.005 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_zero_prior | random | medium | 5 |  | 0.790 ± 0.009 | 0.827 ± 0.007 | 0.874 ± 0.002 | 0.909 ± 0.006 | 0.931 ± 0.002 |
| reach-v3_K16_statsmlp_seedX | 0.1 | population |  | high | 5 | 0.525 ± 0.001 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seedX | 0.1 | population |  | low | 5 | 0.909 ± 0.000 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seedX | 0.1 | population |  | medium | 5 | 0.826 ± 0.001 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seedX | 0.1 | psi_oracle | random | high | 5 |  | 0.718 ± 0.006 | 0.789 ± 0.011 | 0.846 ± 0.010 | 0.900 ± 0.003 | 0.929 ± 0.001 |
| reach-v3_K16_statsmlp_seedX | 0.1 | psi_oracle | random | low | 5 |  | 0.776 ± 0.020 | 0.820 ± 0.017 | 0.863 ± 0.012 | 0.902 ± 0.005 | 0.929 ± 0.006 |
| reach-v3_K16_statsmlp_seedX | 0.1 | psi_oracle | random | medium | 5 |  | 0.773 ± 0.005 | 0.808 ± 0.008 | 0.856 ± 0.004 | 0.900 ± 0.005 | 0.928 ± 0.002 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_pop_prior | random | high | 5 |  | 0.689 ± 0.007 | 0.752 ± 0.006 | 0.803 ± 0.003 | 0.840 ± 0.002 | 0.855 ± 0.002 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_pop_prior | random | low | 5 |  | 0.804 ± 0.018 | 0.823 ± 0.013 | 0.849 ± 0.007 | 0.875 ± 0.003 | 0.886 ± 0.004 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_pop_prior | random | medium | 5 |  | 0.781 ± 0.005 | 0.813 ± 0.011 | 0.850 ± 0.002 | 0.875 ± 0.003 | 0.890 ± 0.003 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_zero_prior | random | high | 5 |  | 0.689 ± 0.008 | 0.752 ± 0.006 | 0.803 ± 0.003 | 0.840 ± 0.002 | 0.855 ± 0.002 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_zero_prior | random | low | 5 |  | 0.801 ± 0.018 | 0.822 ± 0.013 | 0.849 ± 0.007 | 0.875 ± 0.003 | 0.886 ± 0.004 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_zero_prior | random | medium | 5 |  | 0.778 ± 0.004 | 0.812 ± 0.011 | 0.850 ± 0.003 | 0.875 ± 0.004 | 0.890 ± 0.003 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | population |  | high | 5 | 0.513 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seedX_repair | 0.1 | population |  | low | 5 | 0.867 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seedX_repair | 0.1 | population |  | medium | 5 | 0.808 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seedX_repair | 0.1 | psi_oracle | random | high | 5 |  | 0.718 ± 0.006 | 0.789 ± 0.011 | 0.846 ± 0.010 | 0.900 ± 0.003 | 0.929 ± 0.001 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | psi_oracle | random | low | 5 |  | 0.776 ± 0.020 | 0.820 ± 0.017 | 0.863 ± 0.012 | 0.902 ± 0.005 | 0.929 ± 0.006 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | psi_oracle | random | medium | 5 |  | 0.773 ± 0.005 | 0.808 ± 0.008 | 0.856 ± 0.004 | 0.900 ± 0.005 | 0.928 ± 0.002 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_finetune_last | random | high | 3 |  | 0.624 ± 0.021 | 0.651 ± 0.023 | 0.684 ± 0.016 | 0.718 ± 0.013 | 0.741 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_finetune_last | random | low | 3 |  | 0.753 ± 0.025 | 0.755 ± 0.021 | 0.767 ± 0.006 | 0.776 ± 0.002 | 0.785 ± 0.003 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_finetune_last | random | medium | 3 |  | 0.725 ± 0.014 | 0.736 ± 0.010 | 0.756 ± 0.013 | 0.767 ± 0.005 | 0.780 ± 0.003 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_population |  | high | 3 | 0.506 ± 0.001 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_population |  | low | 3 | 0.864 ± 0.006 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_population |  | medium | 3 | 0.811 ± 0.004 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_scratch_last_layer | random | high | 3 |  | 0.625 ± 0.022 | 0.651 ± 0.023 | 0.684 ± 0.017 | 0.718 ± 0.014 | 0.741 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_scratch_last_layer | random | low | 3 |  | 0.722 ± 0.026 | 0.743 ± 0.021 | 0.763 ± 0.006 | 0.776 ± 0.002 | 0.785 ± 0.004 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_scratch_last_layer | random | medium | 3 |  | 0.697 ± 0.013 | 0.726 ± 0.009 | 0.752 ± 0.012 | 0.767 ± 0.005 | 0.780 ± 0.004 |

## reward recovery: Spearman(w.phi, v.psi) on test segments

| run | l2 | method | strategy | group | seeds | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_pop_prior | random | high | 5 |  | 0.556 ± 0.018 | 0.728 ± 0.023 | 0.846 ± 0.011 | 0.926 ± 0.004 | 0.957 ± 0.004 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_pop_prior | random | low | 5 |  | 0.787 ± 0.035 | 0.839 ± 0.030 | 0.894 ± 0.012 | 0.943 ± 0.005 | 0.966 ± 0.005 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_pop_prior | random | medium | 5 |  | 0.724 ± 0.021 | 0.797 ± 0.012 | 0.883 ± 0.003 | 0.937 ± 0.009 | 0.963 ± 0.003 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_zero_prior | random | high | 5 |  | 0.553 ± 0.020 | 0.727 ± 0.024 | 0.846 ± 0.011 | 0.926 ± 0.004 | 0.957 ± 0.004 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_zero_prior | random | low | 5 |  | 0.774 ± 0.036 | 0.834 ± 0.030 | 0.893 ± 0.012 | 0.943 ± 0.005 | 0.966 ± 0.005 |
| reach-v3_K16_statsmlp_seedX | 0.1 | ours_zero_prior | random | medium | 5 |  | 0.711 ± 0.022 | 0.794 ± 0.013 | 0.883 ± 0.004 | 0.937 ± 0.009 | 0.962 ± 0.003 |
| reach-v3_K16_statsmlp_seedX | 0.1 | population |  | high | 5 | 0.075 ± 0.003 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seedX | 0.1 | population |  | low | 5 | 0.936 ± 0.001 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seedX | 0.1 | population |  | medium | 5 | 0.813 ± 0.002 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seedX | 0.1 | psi_oracle | random | high | 5 |  | 0.559 ± 0.017 | 0.724 ± 0.022 | 0.840 ± 0.018 | 0.928 ± 0.004 | 0.962 ± 0.002 |
| reach-v3_K16_statsmlp_seedX | 0.1 | psi_oracle | random | low | 5 |  | 0.684 ± 0.044 | 0.780 ± 0.033 | 0.861 ± 0.019 | 0.927 ± 0.007 | 0.960 ± 0.006 |
| reach-v3_K16_statsmlp_seedX | 0.1 | psi_oracle | random | medium | 5 |  | 0.682 ± 0.007 | 0.760 ± 0.014 | 0.857 ± 0.007 | 0.927 ± 0.009 | 0.960 ± 0.003 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_pop_prior | random | high | 5 |  | 0.494 ± 0.016 | 0.652 ± 0.012 | 0.766 ± 0.006 | 0.836 ± 0.004 | 0.861 ± 0.004 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_pop_prior | random | low | 5 |  | 0.741 ± 0.039 | 0.790 ± 0.029 | 0.842 ± 0.011 | 0.888 ± 0.002 | 0.905 ± 0.003 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_pop_prior | random | medium | 5 |  | 0.706 ± 0.016 | 0.778 ± 0.024 | 0.853 ± 0.006 | 0.895 ± 0.007 | 0.916 ± 0.004 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_zero_prior | random | high | 5 |  | 0.494 ± 0.018 | 0.652 ± 0.012 | 0.766 ± 0.007 | 0.836 ± 0.004 | 0.861 ± 0.004 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_zero_prior | random | low | 5 |  | 0.733 ± 0.041 | 0.788 ± 0.030 | 0.842 ± 0.011 | 0.888 ± 0.002 | 0.905 ± 0.003 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | ours_zero_prior | random | medium | 5 |  | 0.698 ± 0.015 | 0.775 ± 0.024 | 0.852 ± 0.007 | 0.895 ± 0.007 | 0.916 ± 0.004 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | population |  | high | 5 | 0.040 ± 0.014 |  |  |  |  |  |
| reach-v3_K16_transformer_seedX_repair | 0.1 | population |  | low | 5 | 0.874 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seedX_repair | 0.1 | population |  | medium | 5 | 0.784 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seedX_repair | 0.1 | psi_oracle | random | high | 5 |  | 0.559 ± 0.017 | 0.724 ± 0.022 | 0.840 ± 0.018 | 0.928 ± 0.004 | 0.962 ± 0.002 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | psi_oracle | random | low | 5 |  | 0.684 ± 0.044 | 0.780 ± 0.033 | 0.861 ± 0.019 | 0.927 ± 0.007 | 0.960 ± 0.006 |
| reach-v3_K16_transformer_seedX_repair | 0.1 | psi_oracle | random | medium | 5 |  | 0.682 ± 0.007 | 0.760 ± 0.014 | 0.857 ± 0.007 | 0.927 ± 0.009 | 0.960 ± 0.003 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_finetune_last | random | high | 3 |  | 0.344 ± 0.058 | 0.422 ± 0.058 | 0.512 ± 0.042 | 0.605 ± 0.030 | 0.656 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_finetune_last | random | low | 3 |  | 0.647 ± 0.057 | 0.657 ± 0.052 | 0.695 ± 0.018 | 0.722 ± 0.007 | 0.740 ± 0.010 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_finetune_last | random | medium | 3 |  | 0.590 ± 0.039 | 0.622 ± 0.026 | 0.675 ± 0.026 | 0.710 ± 0.014 | 0.736 ± 0.008 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_population |  | high | 3 | 0.019 ± 0.002 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_population |  | low | 3 | 0.873 ± 0.007 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_population |  | medium | 3 | 0.793 ± 0.005 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_scratch_last_layer | random | high | 3 |  | 0.345 ± 0.061 | 0.422 ± 0.059 | 0.512 ± 0.044 | 0.605 ± 0.031 | 0.656 ± 0.015 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_scratch_last_layer | random | low | 3 |  | 0.576 ± 0.064 | 0.632 ± 0.052 | 0.686 ± 0.018 | 0.720 ± 0.007 | 0.740 ± 0.011 |
| reach-v3_K1_prefmmt_pooled_seedX_d64 | 0.1 | pooled_scratch_last_layer | random | medium | 3 |  | 0.523 ± 0.035 | 0.598 ± 0.025 | 0.667 ± 0.025 | 0.708 ± 0.014 | 0.735 ± 0.008 |
