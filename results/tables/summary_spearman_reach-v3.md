# reach-v3: reward recovery: Spearman(w.phi, v.psi) on test segments, mean ± s.e. over unseen users


## low heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_gru_seed0 | 0.1 | ours_pop_prior | random |  | 0.697 ± 0.041 | 0.769 ± 0.026 | 0.838 ± 0.017 | 0.892 ± 0.008 | 0.908 ± 0.008 |
| reach-v3_K16_gru_seed0 | 0.1 | ours_zero_prior | random |  | 0.684 ± 0.043 | 0.765 ± 0.026 | 0.836 ± 0.017 | 0.892 ± 0.008 | 0.908 ± 0.008 |
| reach-v3_K16_gru_seed0 | 0.1 | population |  | 0.899 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_gru_seed0 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.639 ± 0.052 | 0.726 ± 0.031 | 0.806 ± 0.018 | 0.857 ± 0.014 | 0.877 ± 0.010 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.626 ± 0.053 | 0.722 ± 0.031 | 0.805 ± 0.018 | 0.857 ± 0.014 | 0.877 ± 0.010 |
| reach-v3_K16_mlp_seed0 | 0.1 | population |  | 0.875 ± 0.010 |  |  |  |  |  |
| reach-v3_K16_mlp_seed0 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.672 ± 0.042 | 0.751 ± 0.026 | 0.813 ± 0.019 | 0.871 ± 0.010 | 0.888 ± 0.009 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.659 ± 0.043 | 0.745 ± 0.027 | 0.811 ± 0.019 | 0.871 ± 0.010 | 0.888 ± 0.009 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.870 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.743 ± 0.042 | 0.820 ± 0.028 | 0.883 ± 0.014 | 0.942 ± 0.005 | 0.959 ± 0.004 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.730 ± 0.043 | 0.815 ± 0.029 | 0.881 ± 0.015 | 0.942 ± 0.006 | 0.959 ± 0.004 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.935 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_pop_prior | random |  | 0.783 ± 0.041 | 0.871 ± 0.014 | 0.913 ± 0.011 | 0.936 ± 0.013 | 0.965 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_zero_prior | random |  | 0.765 ± 0.045 | 0.867 ± 0.015 | 0.913 ± 0.011 | 0.936 ± 0.013 | 0.965 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | population |  | 0.937 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed1 | 0.1 | psi_oracle | random |  | 0.690 ± 0.041 | 0.825 ± 0.016 | 0.890 ± 0.011 | 0.922 ± 0.012 | 0.962 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_pop_prior | random |  | 0.796 ± 0.034 | 0.839 ± 0.020 | 0.889 ± 0.017 | 0.947 ± 0.009 | 0.968 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_zero_prior | random |  | 0.788 ± 0.035 | 0.836 ± 0.021 | 0.888 ± 0.017 | 0.947 ± 0.009 | 0.968 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | population |  | 0.936 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed2 | 0.1 | psi_oracle | random |  | 0.716 ± 0.035 | 0.785 ± 0.020 | 0.854 ± 0.015 | 0.933 ± 0.008 | 0.963 ± 0.004 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_pop_prior | random |  | 0.838 ± 0.024 | 0.865 ± 0.021 | 0.898 ± 0.010 | 0.949 ± 0.007 | 0.971 ± 0.003 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_zero_prior | random |  | 0.827 ± 0.025 | 0.859 ± 0.022 | 0.897 ± 0.010 | 0.949 ± 0.007 | 0.971 ± 0.003 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | population |  | 0.936 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed3 | 0.1 | psi_oracle | random |  | 0.733 ± 0.027 | 0.796 ± 0.026 | 0.869 ± 0.011 | 0.936 ± 0.007 | 0.966 ± 0.003 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_pop_prior | random |  | 0.774 ± 0.026 | 0.800 ± 0.022 | 0.889 ± 0.013 | 0.939 ± 0.009 | 0.965 ± 0.003 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_zero_prior | random |  | 0.758 ± 0.027 | 0.794 ± 0.022 | 0.888 ± 0.013 | 0.939 ± 0.009 | 0.965 ± 0.003 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | population |  | 0.935 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed4 | 0.1 | psi_oracle | random |  | 0.661 ± 0.032 | 0.751 ± 0.024 | 0.852 ± 0.014 | 0.925 ± 0.009 | 0.958 ± 0.003 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | ensemble_variance |  | 0.674 ± 0.047 | 0.811 ± 0.017 | 0.841 ± 0.016 | 0.894 ± 0.009 | 0.906 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | entropy |  | 0.674 ± 0.047 | 0.753 ± 0.031 | 0.845 ± 0.015 | 0.890 ± 0.011 | 0.909 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.674 ± 0.047 | 0.747 ± 0.034 | 0.833 ± 0.019 | 0.887 ± 0.010 | 0.902 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | ensemble_variance |  | 0.661 ± 0.048 | 0.808 ± 0.018 | 0.840 ± 0.016 | 0.893 ± 0.009 | 0.906 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | entropy |  | 0.661 ± 0.048 | 0.749 ± 0.032 | 0.843 ± 0.015 | 0.889 ± 0.011 | 0.909 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.661 ± 0.048 | 0.742 ± 0.035 | 0.832 ± 0.019 | 0.887 ± 0.010 | 0.902 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 0.1 | population |  | 0.879 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 1 | ours_pop_prior | random |  | 0.792 ± 0.031 | 0.847 ± 0.023 | 0.877 ± 0.012 | 0.901 ± 0.008 | 0.908 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 1 | ours_zero_prior | random |  | 0.731 ± 0.041 | 0.820 ± 0.028 | 0.869 ± 0.013 | 0.901 ± 0.008 | 0.908 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 1 | population |  | 0.879 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 1 | psi_oracle | random |  | 0.693 ± 0.042 | 0.809 ± 0.030 | 0.888 ± 0.015 | 0.946 ± 0.006 | 0.962 ± 0.003 |
| reach-v3_K16_transformer_seed0 | 10 | ours_pop_prior | random |  | 0.884 ± 0.007 | 0.887 ± 0.007 | 0.892 ± 0.006 | 0.900 ± 0.006 | 0.907 ± 0.007 |
| reach-v3_K16_transformer_seed0 | 10 | ours_zero_prior | random |  | 0.747 ± 0.044 | 0.862 ± 0.023 | 0.890 ± 0.007 | 0.900 ± 0.006 | 0.907 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 10 | population |  | 0.879 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 10 | psi_oracle | random |  | 0.727 ± 0.038 | 0.845 ± 0.030 | 0.910 ± 0.016 | 0.949 ± 0.007 | 0.963 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 100 | ours_pop_prior | random |  | 0.880 ± 0.008 | 0.880 ± 0.007 | 0.881 ± 0.007 | 0.883 ± 0.007 | 0.886 ± 0.007 |
| reach-v3_K16_transformer_seed0 | 100 | ours_zero_prior | random |  | 0.746 ± 0.045 | 0.859 ± 0.022 | 0.881 ± 0.007 | 0.884 ± 0.007 | 0.887 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 100 | population |  | 0.879 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 100 | psi_oracle | random |  | 0.731 ± 0.037 | 0.850 ± 0.030 | 0.907 ± 0.018 | 0.936 ± 0.010 | 0.946 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | ensemble_variance |  | 0.674 ± 0.047 | 0.769 ± 0.030 | 0.863 ± 0.023 | 0.902 ± 0.010 | 0.915 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | entropy |  | 0.674 ± 0.047 | 0.778 ± 0.035 | 0.839 ± 0.027 | 0.885 ± 0.021 | 0.902 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | random |  | 0.674 ± 0.047 | 0.747 ± 0.034 | 0.833 ± 0.019 | 0.887 ± 0.010 | 0.902 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | ensemble_variance |  | 0.661 ± 0.048 | 0.764 ± 0.031 | 0.862 ± 0.023 | 0.902 ± 0.010 | 0.915 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | entropy |  | 0.661 ± 0.048 | 0.775 ± 0.035 | 0.837 ± 0.027 | 0.884 ± 0.021 | 0.901 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | random |  | 0.661 ± 0.048 | 0.742 ± 0.035 | 0.832 ± 0.019 | 0.887 ± 0.010 | 0.902 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | population |  | 0.879 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0_repair | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_pop_prior | random |  | 0.751 ± 0.039 | 0.828 ± 0.013 | 0.859 ± 0.013 | 0.885 ± 0.012 | 0.905 ± 0.008 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_zero_prior | random |  | 0.743 ± 0.041 | 0.826 ± 0.013 | 0.859 ± 0.013 | 0.885 ± 0.012 | 0.905 ± 0.008 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | population |  | 0.868 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_transformer_seed1_repair | 0.1 | psi_oracle | random |  | 0.690 ± 0.041 | 0.825 ± 0.016 | 0.890 ± 0.011 | 0.922 ± 0.012 | 0.962 ± 0.005 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_pop_prior | random |  | 0.750 ± 0.034 | 0.790 ± 0.020 | 0.834 ± 0.016 | 0.887 ± 0.011 | 0.900 ± 0.009 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_zero_prior | random |  | 0.744 ± 0.035 | 0.788 ± 0.020 | 0.834 ± 0.016 | 0.887 ± 0.011 | 0.900 ± 0.009 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | population |  | 0.872 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed2_repair | 0.1 | psi_oracle | random |  | 0.716 ± 0.035 | 0.785 ± 0.020 | 0.854 ± 0.015 | 0.933 ± 0.008 | 0.963 ± 0.004 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_pop_prior | random |  | 0.778 ± 0.029 | 0.791 ± 0.023 | 0.838 ± 0.012 | 0.891 ± 0.011 | 0.907 ± 0.008 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_zero_prior | random |  | 0.769 ± 0.030 | 0.788 ± 0.023 | 0.838 ± 0.012 | 0.891 ± 0.011 | 0.907 ± 0.008 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | population |  | 0.874 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_transformer_seed3_repair | 0.1 | psi_oracle | random |  | 0.733 ± 0.027 | 0.796 ± 0.026 | 0.869 ± 0.011 | 0.936 ± 0.007 | 0.966 ± 0.003 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_pop_prior | random |  | 0.753 ± 0.030 | 0.797 ± 0.019 | 0.847 ± 0.015 | 0.888 ± 0.011 | 0.909 ± 0.008 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_zero_prior | random |  | 0.747 ± 0.030 | 0.795 ± 0.019 | 0.846 ± 0.015 | 0.888 ± 0.011 | 0.909 ± 0.008 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | population |  | 0.875 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_transformer_seed4_repair | 0.1 | psi_oracle | random |  | 0.661 ± 0.032 | 0.751 ± 0.024 | 0.852 ± 0.014 | 0.925 ± 0.009 | 0.958 ± 0.003 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.592 ± 0.045 | 0.598 ± 0.040 | 0.680 ± 0.024 | 0.720 ± 0.017 | 0.747 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.874 ± 0.009 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.514 ± 0.048 | 0.572 ± 0.041 | 0.673 ± 0.025 | 0.719 ± 0.017 | 0.746 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_finetune_last | random |  | 0.645 ± 0.037 | 0.679 ± 0.020 | 0.715 ± 0.018 | 0.729 ± 0.017 | 0.746 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_population |  | 0.866 ± 0.011 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.573 ± 0.044 | 0.654 ± 0.022 | 0.707 ± 0.018 | 0.727 ± 0.017 | 0.746 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_finetune_last | random |  | 0.706 ± 0.030 | 0.696 ± 0.024 | 0.690 ± 0.023 | 0.716 ± 0.012 | 0.729 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_population |  | 0.879 ± 0.008 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.642 ± 0.034 | 0.669 ± 0.024 | 0.679 ± 0.023 | 0.713 ± 0.012 | 0.728 ± 0.014 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.649 ± 0.044 | 0.720 ± 0.026 | 0.816 ± 0.017 | 0.864 ± 0.012 | 0.882 ± 0.009 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.640 ± 0.044 | 0.717 ± 0.027 | 0.815 ± 0.017 | 0.864 ± 0.012 | 0.882 ± 0.009 |
| reach-v3_K32_transformer_seed0 | 0.1 | population |  | 0.876 ± 0.008 |  |  |  |  |  |
| reach-v3_K32_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.315 ± 0.034 | 0.411 ± 0.031 | 0.558 ± 0.019 | 0.638 ± 0.013 | 0.666 ± 0.011 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.313 ± 0.034 | 0.410 ± 0.031 | 0.558 ± 0.019 | 0.638 ± 0.013 | 0.666 ± 0.011 |
| reach-v3_K4_transformer_seed0 | 0.1 | population |  | 0.627 ± 0.014 |  |  |  |  |  |
| reach-v3_K4_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.755 ± 0.040 | 0.848 ± 0.020 | 0.871 ± 0.012 | 0.892 ± 0.009 | 0.900 ± 0.008 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.752 ± 0.040 | 0.848 ± 0.021 | 0.871 ± 0.012 | 0.892 ± 0.009 | 0.900 ± 0.008 |
| reach-v3_K8_transformer_seed0 | 0.1 | population |  | 0.882 ± 0.008 |  |  |  |  |  |
| reach-v3_K8_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.622 ± 0.045 | 0.746 ± 0.030 | 0.842 ± 0.019 | 0.920 ± 0.006 | 0.950 ± 0.004 |

## medium heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_gru_seed0 | 0.1 | ours_pop_prior | random |  | 0.678 ± 0.034 | 0.740 ± 0.036 | 0.850 ± 0.018 | 0.906 ± 0.009 | 0.922 ± 0.009 |
| reach-v3_K16_gru_seed0 | 0.1 | ours_zero_prior | random |  | 0.668 ± 0.035 | 0.738 ± 0.036 | 0.850 ± 0.018 | 0.905 ± 0.009 | 0.922 ± 0.009 |
| reach-v3_K16_gru_seed0 | 0.1 | population |  | 0.810 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_gru_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.684 ± 0.036 | 0.731 ± 0.038 | 0.824 ± 0.021 | 0.888 ± 0.013 | 0.903 ± 0.012 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.672 ± 0.037 | 0.728 ± 0.039 | 0.824 ± 0.022 | 0.888 ± 0.013 | 0.903 ± 0.012 |
| reach-v3_K16_mlp_seed0 | 0.1 | population |  | 0.805 ± 0.014 |  |  |  |  |  |
| reach-v3_K16_mlp_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.670 ± 0.030 | 0.728 ± 0.033 | 0.833 ± 0.021 | 0.897 ± 0.011 | 0.909 ± 0.012 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.658 ± 0.031 | 0.725 ± 0.033 | 0.832 ± 0.021 | 0.897 ± 0.011 | 0.909 ± 0.012 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.780 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.732 ± 0.028 | 0.781 ± 0.029 | 0.882 ± 0.017 | 0.945 ± 0.006 | 0.962 ± 0.006 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.724 ± 0.029 | 0.777 ± 0.030 | 0.881 ± 0.017 | 0.945 ± 0.006 | 0.962 ± 0.006 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.811 ± 0.011 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_pop_prior | random |  | 0.726 ± 0.026 | 0.813 ± 0.021 | 0.887 ± 0.019 | 0.943 ± 0.007 | 0.966 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_zero_prior | random |  | 0.715 ± 0.028 | 0.811 ± 0.021 | 0.887 ± 0.019 | 0.943 ± 0.007 | 0.966 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | population |  | 0.815 ± 0.010 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed1 | 0.1 | psi_oracle | random |  | 0.681 ± 0.030 | 0.774 ± 0.019 | 0.856 ± 0.018 | 0.934 ± 0.005 | 0.965 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_pop_prior | random |  | 0.748 ± 0.032 | 0.805 ± 0.022 | 0.886 ± 0.012 | 0.942 ± 0.008 | 0.960 ± 0.006 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_zero_prior | random |  | 0.728 ± 0.038 | 0.802 ± 0.022 | 0.886 ± 0.012 | 0.942 ± 0.008 | 0.960 ± 0.006 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | population |  | 0.815 ± 0.010 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed2 | 0.1 | psi_oracle | random |  | 0.689 ± 0.046 | 0.771 ± 0.024 | 0.853 ± 0.015 | 0.932 ± 0.007 | 0.960 ± 0.004 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_pop_prior | random |  | 0.721 ± 0.044 | 0.792 ± 0.026 | 0.884 ± 0.017 | 0.930 ± 0.010 | 0.961 ± 0.005 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_zero_prior | random |  | 0.713 ± 0.046 | 0.789 ± 0.027 | 0.883 ± 0.017 | 0.930 ± 0.010 | 0.961 ± 0.005 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | population |  | 0.813 ± 0.011 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed3 | 0.1 | psi_oracle | random |  | 0.687 ± 0.042 | 0.764 ± 0.025 | 0.867 ± 0.017 | 0.921 ± 0.009 | 0.957 ± 0.005 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_pop_prior | random |  | 0.690 ± 0.039 | 0.793 ± 0.027 | 0.878 ± 0.016 | 0.925 ± 0.012 | 0.964 ± 0.004 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_zero_prior | random |  | 0.673 ± 0.041 | 0.789 ± 0.028 | 0.878 ± 0.016 | 0.925 ± 0.012 | 0.964 ± 0.004 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | population |  | 0.811 ± 0.011 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed4 | 0.1 | psi_oracle | random |  | 0.671 ± 0.031 | 0.750 ± 0.029 | 0.851 ± 0.016 | 0.914 ± 0.012 | 0.960 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | ensemble_variance |  | 0.712 ± 0.026 | 0.780 ± 0.019 | 0.825 ± 0.018 | 0.887 ± 0.014 | 0.910 ± 0.014 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | entropy |  | 0.712 ± 0.026 | 0.770 ± 0.024 | 0.853 ± 0.018 | 0.905 ± 0.011 | 0.922 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.712 ± 0.026 | 0.761 ± 0.029 | 0.851 ± 0.016 | 0.905 ± 0.010 | 0.919 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | ensemble_variance |  | 0.701 ± 0.027 | 0.776 ± 0.020 | 0.824 ± 0.018 | 0.886 ± 0.014 | 0.910 ± 0.014 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | entropy |  | 0.701 ± 0.027 | 0.766 ± 0.025 | 0.852 ± 0.019 | 0.905 ± 0.011 | 0.922 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.701 ± 0.027 | 0.757 ± 0.030 | 0.850 ± 0.016 | 0.905 ± 0.010 | 0.919 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 0.1 | population |  | 0.788 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 1 | ours_pop_prior | random |  | 0.802 ± 0.013 | 0.833 ± 0.014 | 0.874 ± 0.013 | 0.909 ± 0.010 | 0.921 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 1 | ours_zero_prior | random |  | 0.770 ± 0.016 | 0.808 ± 0.020 | 0.873 ± 0.013 | 0.910 ± 0.010 | 0.921 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 1 | population |  | 0.788 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 1 | psi_oracle | random |  | 0.749 ± 0.024 | 0.817 ± 0.026 | 0.899 ± 0.015 | 0.952 ± 0.006 | 0.967 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 10 | ours_pop_prior | random |  | 0.800 ± 0.008 | 0.811 ± 0.008 | 0.831 ± 0.008 | 0.867 ± 0.009 | 0.893 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 10 | ours_zero_prior | random |  | 0.774 ± 0.018 | 0.804 ± 0.016 | 0.842 ± 0.009 | 0.875 ± 0.009 | 0.898 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 10 | population |  | 0.788 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 10 | psi_oracle | random |  | 0.776 ± 0.023 | 0.844 ± 0.022 | 0.911 ± 0.014 | 0.950 ± 0.009 | 0.963 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 100 | ours_pop_prior | random |  | 0.789 ± 0.007 | 0.790 ± 0.007 | 0.793 ± 0.007 | 0.800 ± 0.006 | 0.811 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 100 | ours_zero_prior | random |  | 0.763 ± 0.020 | 0.783 ± 0.016 | 0.803 ± 0.006 | 0.812 ± 0.006 | 0.824 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 100 | population |  | 0.788 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 100 | psi_oracle | random |  | 0.775 ± 0.025 | 0.840 ± 0.025 | 0.901 ± 0.016 | 0.925 ± 0.016 | 0.938 ± 0.013 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | ensemble_variance |  | 0.712 ± 0.026 | 0.761 ± 0.024 | 0.867 ± 0.015 | 0.906 ± 0.014 | 0.925 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | entropy |  | 0.712 ± 0.026 | 0.781 ± 0.022 | 0.819 ± 0.022 | 0.899 ± 0.012 | 0.923 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | random |  | 0.712 ± 0.026 | 0.761 ± 0.029 | 0.851 ± 0.016 | 0.905 ± 0.010 | 0.919 ± 0.010 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | ensemble_variance |  | 0.701 ± 0.027 | 0.757 ± 0.024 | 0.866 ± 0.015 | 0.906 ± 0.014 | 0.925 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | entropy |  | 0.701 ± 0.027 | 0.777 ± 0.023 | 0.817 ± 0.022 | 0.899 ± 0.012 | 0.923 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | random |  | 0.701 ± 0.027 | 0.757 ± 0.030 | 0.850 ± 0.016 | 0.905 ± 0.010 | 0.919 ± 0.010 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | population |  | 0.788 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0_repair | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_pop_prior | random |  | 0.693 ± 0.030 | 0.797 ± 0.020 | 0.862 ± 0.015 | 0.899 ± 0.012 | 0.917 ± 0.011 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_zero_prior | random |  | 0.688 ± 0.031 | 0.796 ± 0.020 | 0.862 ± 0.015 | 0.899 ± 0.012 | 0.917 ± 0.011 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | population |  | 0.777 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed1_repair | 0.1 | psi_oracle | random |  | 0.681 ± 0.030 | 0.774 ± 0.019 | 0.856 ± 0.018 | 0.934 ± 0.005 | 0.965 ± 0.005 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_pop_prior | random |  | 0.722 ± 0.035 | 0.787 ± 0.020 | 0.854 ± 0.013 | 0.896 ± 0.013 | 0.909 ± 0.013 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_zero_prior | random |  | 0.714 ± 0.036 | 0.785 ± 0.020 | 0.854 ± 0.013 | 0.895 ± 0.013 | 0.909 ± 0.013 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | population |  | 0.794 ± 0.011 |  |  |  |  |  |
| reach-v3_K16_transformer_seed2_repair | 0.1 | psi_oracle | random |  | 0.689 ± 0.046 | 0.771 ± 0.024 | 0.853 ± 0.015 | 0.932 ± 0.007 | 0.960 ± 0.004 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_pop_prior | random |  | 0.684 ± 0.044 | 0.745 ± 0.028 | 0.844 ± 0.023 | 0.886 ± 0.015 | 0.916 ± 0.009 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_zero_prior | random |  | 0.677 ± 0.046 | 0.742 ± 0.029 | 0.844 ± 0.023 | 0.886 ± 0.015 | 0.916 ± 0.009 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | population |  | 0.780 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_transformer_seed3_repair | 0.1 | psi_oracle | random |  | 0.687 ± 0.042 | 0.764 ± 0.025 | 0.867 ± 0.017 | 0.921 ± 0.009 | 0.957 ± 0.005 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_pop_prior | random |  | 0.717 ± 0.026 | 0.798 ± 0.025 | 0.852 ± 0.017 | 0.891 ± 0.014 | 0.918 ± 0.010 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_zero_prior | random |  | 0.708 ± 0.027 | 0.796 ± 0.025 | 0.851 ± 0.017 | 0.891 ± 0.014 | 0.918 ± 0.010 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | population |  | 0.782 ± 0.009 |  |  |  |  |  |
| reach-v3_K16_transformer_seed4_repair | 0.1 | psi_oracle | random |  | 0.671 ± 0.031 | 0.750 ± 0.029 | 0.851 ± 0.016 | 0.914 ± 0.012 | 0.960 ± 0.004 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.590 ± 0.031 | 0.599 ± 0.034 | 0.687 ± 0.021 | 0.722 ± 0.013 | 0.745 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.793 ± 0.011 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.524 ± 0.032 | 0.574 ± 0.034 | 0.680 ± 0.021 | 0.721 ± 0.013 | 0.744 ± 0.014 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_finetune_last | random |  | 0.550 ± 0.041 | 0.617 ± 0.029 | 0.645 ± 0.023 | 0.696 ± 0.018 | 0.732 ± 0.016 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_population |  | 0.788 ± 0.015 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.488 ± 0.042 | 0.596 ± 0.029 | 0.638 ± 0.024 | 0.694 ± 0.018 | 0.732 ± 0.017 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_finetune_last | random |  | 0.629 ± 0.023 | 0.650 ± 0.024 | 0.693 ± 0.016 | 0.713 ± 0.015 | 0.730 ± 0.015 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_population |  | 0.798 ± 0.010 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.558 ± 0.026 | 0.624 ± 0.026 | 0.683 ± 0.016 | 0.710 ± 0.015 | 0.729 ± 0.015 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.645 ± 0.040 | 0.699 ± 0.036 | 0.819 ± 0.022 | 0.889 ± 0.011 | 0.906 ± 0.011 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.634 ± 0.040 | 0.697 ± 0.037 | 0.819 ± 0.022 | 0.889 ± 0.011 | 0.906 ± 0.011 |
| reach-v3_K32_transformer_seed0 | 0.1 | population |  | 0.782 ± 0.007 |  |  |  |  |  |
| reach-v3_K32_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.350 ± 0.045 | 0.441 ± 0.042 | 0.570 ± 0.029 | 0.642 ± 0.026 | 0.679 ± 0.020 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.347 ± 0.045 | 0.441 ± 0.042 | 0.569 ± 0.029 | 0.642 ± 0.026 | 0.679 ± 0.020 |
| reach-v3_K4_transformer_seed0 | 0.1 | population |  | 0.609 ± 0.026 |  |  |  |  |  |
| reach-v3_K4_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.771 ± 0.021 | 0.821 ± 0.017 | 0.861 ± 0.014 | 0.897 ± 0.012 | 0.908 ± 0.012 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.772 ± 0.022 | 0.823 ± 0.017 | 0.862 ± 0.015 | 0.897 ± 0.012 | 0.908 ± 0.012 |
| reach-v3_K8_transformer_seed0 | 0.1 | population |  | 0.796 ± 0.008 |  |  |  |  |  |
| reach-v3_K8_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.681 ± 0.035 | 0.741 ± 0.035 | 0.860 ± 0.018 | 0.935 ± 0.006 | 0.960 ± 0.005 |

## high heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_gru_seed0 | 0.1 | ours_pop_prior | random |  | 0.506 ± 0.051 | 0.649 ± 0.034 | 0.782 ± 0.021 | 0.848 ± 0.018 | 0.877 ± 0.014 |
| reach-v3_K16_gru_seed0 | 0.1 | ours_zero_prior | random |  | 0.501 ± 0.051 | 0.649 ± 0.034 | 0.782 ± 0.021 | 0.848 ± 0.017 | 0.877 ± 0.014 |
| reach-v3_K16_gru_seed0 | 0.1 | population |  | 0.028 ± 0.109 |  |  |  |  |  |
| reach-v3_K16_gru_seed0 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.471 ± 0.049 | 0.612 ± 0.035 | 0.733 ± 0.024 | 0.807 ± 0.022 | 0.833 ± 0.019 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.470 ± 0.050 | 0.612 ± 0.035 | 0.733 ± 0.024 | 0.807 ± 0.022 | 0.834 ± 0.019 |
| reach-v3_K16_mlp_seed0 | 0.1 | population |  | 0.000 ± 0.107 |  |  |  |  |  |
| reach-v3_K16_mlp_seed0 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.496 ± 0.051 | 0.635 ± 0.030 | 0.759 ± 0.023 | 0.823 ± 0.020 | 0.851 ± 0.016 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.491 ± 0.052 | 0.634 ± 0.030 | 0.758 ± 0.023 | 0.823 ± 0.020 | 0.851 ± 0.016 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.036 ± 0.106 |  |  |  |  |  |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.560 ± 0.039 | 0.709 ± 0.028 | 0.843 ± 0.019 | 0.925 ± 0.010 | 0.960 ± 0.006 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.555 ± 0.040 | 0.708 ± 0.028 | 0.843 ± 0.019 | 0.925 ± 0.010 | 0.960 ± 0.006 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.078 ± 0.115 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_pop_prior | random |  | 0.530 ± 0.049 | 0.739 ± 0.035 | 0.843 ± 0.021 | 0.920 ± 0.014 | 0.951 ± 0.010 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_zero_prior | random |  | 0.527 ± 0.050 | 0.738 ± 0.036 | 0.843 ± 0.021 | 0.920 ± 0.014 | 0.951 ± 0.010 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | population |  | 0.073 ± 0.115 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed1 | 0.1 | psi_oracle | random |  | 0.542 ± 0.040 | 0.730 ± 0.034 | 0.834 ± 0.016 | 0.925 ± 0.011 | 0.959 ± 0.006 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_pop_prior | random |  | 0.579 ± 0.029 | 0.764 ± 0.025 | 0.866 ± 0.014 | 0.929 ± 0.011 | 0.956 ± 0.007 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_zero_prior | random |  | 0.582 ± 0.029 | 0.764 ± 0.025 | 0.866 ± 0.014 | 0.929 ± 0.011 | 0.956 ± 0.007 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | population |  | 0.072 ± 0.115 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed2 | 0.1 | psi_oracle | random |  | 0.587 ± 0.030 | 0.759 ± 0.022 | 0.871 ± 0.013 | 0.932 ± 0.008 | 0.963 ± 0.003 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_pop_prior | random |  | 0.561 ± 0.052 | 0.719 ± 0.034 | 0.842 ± 0.020 | 0.929 ± 0.009 | 0.956 ± 0.007 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_zero_prior | random |  | 0.558 ± 0.052 | 0.720 ± 0.034 | 0.841 ± 0.020 | 0.929 ± 0.009 | 0.956 ± 0.007 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | population |  | 0.076 ± 0.115 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed3 | 0.1 | psi_oracle | random |  | 0.554 ± 0.044 | 0.708 ± 0.035 | 0.833 ± 0.016 | 0.932 ± 0.005 | 0.963 ± 0.004 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_pop_prior | random |  | 0.549 ± 0.040 | 0.711 ± 0.032 | 0.838 ± 0.023 | 0.927 ± 0.010 | 0.961 ± 0.006 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_zero_prior | random |  | 0.541 ± 0.040 | 0.707 ± 0.031 | 0.837 ± 0.023 | 0.927 ± 0.010 | 0.961 ± 0.006 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | population |  | 0.079 ± 0.115 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed4 | 0.1 | psi_oracle | random |  | 0.557 ± 0.037 | 0.715 ± 0.029 | 0.826 ± 0.019 | 0.926 ± 0.009 | 0.963 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | ensemble_variance |  | 0.494 ± 0.043 | 0.619 ± 0.042 | 0.739 ± 0.029 | 0.827 ± 0.018 | 0.857 ± 0.016 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | entropy |  | 0.494 ± 0.043 | 0.658 ± 0.037 | 0.759 ± 0.026 | 0.840 ± 0.019 | 0.865 ± 0.016 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.494 ± 0.043 | 0.633 ± 0.037 | 0.759 ± 0.024 | 0.837 ± 0.018 | 0.866 ± 0.015 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | ensemble_variance |  | 0.496 ± 0.044 | 0.620 ± 0.042 | 0.739 ± 0.030 | 0.827 ± 0.018 | 0.857 ± 0.016 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | entropy |  | 0.496 ± 0.044 | 0.658 ± 0.037 | 0.760 ± 0.027 | 0.840 ± 0.019 | 0.865 ± 0.016 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.496 ± 0.044 | 0.634 ± 0.037 | 0.758 ± 0.024 | 0.837 ± 0.018 | 0.866 ± 0.015 |
| reach-v3_K16_transformer_seed0 | 0.1 | population |  | 0.042 ± 0.108 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 1 | ours_pop_prior | random |  | 0.484 ± 0.046 | 0.606 ± 0.042 | 0.729 ± 0.031 | 0.809 ± 0.024 | 0.848 ± 0.018 |
| reach-v3_K16_transformer_seed0 | 1 | ours_zero_prior | random |  | 0.470 ± 0.049 | 0.609 ± 0.044 | 0.730 ± 0.032 | 0.809 ± 0.025 | 0.848 ± 0.018 |
| reach-v3_K16_transformer_seed0 | 1 | population |  | 0.042 ± 0.108 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 1 | psi_oracle | random |  | 0.578 ± 0.039 | 0.728 ± 0.028 | 0.845 ± 0.020 | 0.931 ± 0.009 | 0.964 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 10 | ours_pop_prior | random |  | 0.146 ± 0.094 | 0.422 ± 0.051 | 0.553 ± 0.041 | 0.703 ± 0.031 | 0.775 ± 0.028 |
| reach-v3_K16_transformer_seed0 | 10 | ours_zero_prior | random |  | 0.385 ± 0.056 | 0.501 ± 0.053 | 0.611 ± 0.042 | 0.707 ± 0.034 | 0.777 ± 0.031 |
| reach-v3_K16_transformer_seed0 | 10 | population |  | 0.042 ± 0.108 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 10 | psi_oracle | random |  | 0.554 ± 0.043 | 0.685 ± 0.037 | 0.802 ± 0.024 | 0.896 ± 0.016 | 0.941 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 100 | ours_pop_prior | random |  | 0.043 ± 0.108 | 0.044 ± 0.109 | 0.047 ± 0.109 | 0.099 ± 0.098 | 0.420 ± 0.059 |
| reach-v3_K16_transformer_seed0 | 100 | ours_zero_prior | random |  | 0.351 ± 0.059 | 0.434 ± 0.056 | 0.473 ± 0.050 | 0.545 ± 0.039 | 0.610 ± 0.034 |
| reach-v3_K16_transformer_seed0 | 100 | population |  | 0.042 ± 0.108 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 100 | psi_oracle | random |  | 0.540 ± 0.043 | 0.647 ± 0.040 | 0.756 ± 0.028 | 0.829 ± 0.024 | 0.880 ± 0.018 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | ensemble_variance |  | 0.494 ± 0.043 | 0.625 ± 0.040 | 0.739 ± 0.029 | 0.828 ± 0.022 | 0.859 ± 0.019 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | entropy |  | 0.494 ± 0.043 | 0.610 ± 0.038 | 0.722 ± 0.033 | 0.822 ± 0.021 | 0.849 ± 0.020 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | random |  | 0.494 ± 0.043 | 0.633 ± 0.037 | 0.759 ± 0.024 | 0.837 ± 0.018 | 0.866 ± 0.015 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | ensemble_variance |  | 0.496 ± 0.044 | 0.624 ± 0.040 | 0.738 ± 0.029 | 0.828 ± 0.022 | 0.859 ± 0.019 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | entropy |  | 0.496 ± 0.044 | 0.609 ± 0.039 | 0.722 ± 0.033 | 0.823 ± 0.021 | 0.849 ± 0.020 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | random |  | 0.496 ± 0.044 | 0.634 ± 0.037 | 0.758 ± 0.024 | 0.837 ± 0.018 | 0.866 ± 0.015 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | population |  | 0.042 ± 0.108 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0_repair | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_pop_prior | random |  | 0.476 ± 0.050 | 0.660 ± 0.036 | 0.774 ± 0.024 | 0.832 ± 0.017 | 0.859 ± 0.016 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_zero_prior | random |  | 0.474 ± 0.050 | 0.659 ± 0.037 | 0.774 ± 0.024 | 0.832 ± 0.017 | 0.859 ± 0.016 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | population |  | 0.046 ± 0.107 |  |  |  |  |  |
| reach-v3_K16_transformer_seed1_repair | 0.1 | psi_oracle | random |  | 0.542 ± 0.040 | 0.730 ± 0.034 | 0.834 ± 0.016 | 0.925 ± 0.011 | 0.959 ± 0.006 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_pop_prior | random |  | 0.482 ± 0.043 | 0.648 ± 0.036 | 0.762 ± 0.030 | 0.837 ± 0.018 | 0.856 ± 0.015 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_zero_prior | random |  | 0.483 ± 0.043 | 0.648 ± 0.035 | 0.762 ± 0.030 | 0.837 ± 0.018 | 0.856 ± 0.015 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | population |  | 0.015 ± 0.106 |  |  |  |  |  |
| reach-v3_K16_transformer_seed2_repair | 0.1 | psi_oracle | random |  | 0.587 ± 0.030 | 0.759 ± 0.022 | 0.871 ± 0.013 | 0.932 ± 0.008 | 0.963 ± 0.003 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_pop_prior | random |  | 0.498 ± 0.054 | 0.665 ± 0.035 | 0.763 ± 0.022 | 0.832 ± 0.018 | 0.859 ± 0.016 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_zero_prior | random |  | 0.497 ± 0.053 | 0.666 ± 0.035 | 0.763 ± 0.022 | 0.832 ± 0.018 | 0.859 ± 0.016 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | population |  | 0.048 ± 0.107 |  |  |  |  |  |
| reach-v3_K16_transformer_seed3_repair | 0.1 | psi_oracle | random |  | 0.554 ± 0.044 | 0.708 ± 0.035 | 0.833 ± 0.016 | 0.932 ± 0.005 | 0.963 ± 0.004 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_pop_prior | random |  | 0.518 ± 0.042 | 0.655 ± 0.033 | 0.770 ± 0.027 | 0.841 ± 0.019 | 0.864 ± 0.016 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_zero_prior | random |  | 0.520 ± 0.042 | 0.655 ± 0.033 | 0.770 ± 0.027 | 0.841 ± 0.019 | 0.864 ± 0.016 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | population |  | 0.049 ± 0.108 |  |  |  |  |  |
| reach-v3_K16_transformer_seed4_repair | 0.1 | psi_oracle | random |  | 0.557 ± 0.037 | 0.715 ± 0.029 | 0.826 ± 0.019 | 0.926 ± 0.009 | 0.963 ± 0.005 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.379 ± 0.040 | 0.443 ± 0.033 | 0.519 ± 0.029 | 0.613 ± 0.021 | 0.663 ± 0.018 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.022 ± 0.107 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.380 ± 0.043 | 0.447 ± 0.034 | 0.519 ± 0.029 | 0.613 ± 0.021 | 0.664 ± 0.019 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_finetune_last | random |  | 0.277 ± 0.045 | 0.355 ± 0.045 | 0.468 ± 0.032 | 0.571 ± 0.026 | 0.640 ± 0.024 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_population |  | 0.017 ± 0.106 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.275 ± 0.048 | 0.354 ± 0.046 | 0.466 ± 0.033 | 0.571 ± 0.026 | 0.640 ± 0.024 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_finetune_last | random |  | 0.374 ± 0.042 | 0.466 ± 0.038 | 0.551 ± 0.029 | 0.630 ± 0.022 | 0.666 ± 0.020 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_population |  | 0.019 ± 0.107 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.381 ± 0.044 | 0.465 ± 0.039 | 0.552 ± 0.030 | 0.630 ± 0.022 | 0.666 ± 0.021 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.476 ± 0.047 | 0.621 ± 0.034 | 0.751 ± 0.022 | 0.825 ± 0.019 | 0.856 ± 0.015 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.474 ± 0.048 | 0.621 ± 0.034 | 0.751 ± 0.022 | 0.825 ± 0.019 | 0.856 ± 0.015 |
| reach-v3_K32_transformer_seed0 | 0.1 | population |  | 0.049 ± 0.108 |  |  |  |  |  |
| reach-v3_K32_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.209 ± 0.036 | 0.304 ± 0.045 | 0.392 ± 0.038 | 0.489 ± 0.036 | 0.518 ± 0.039 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.209 ± 0.036 | 0.304 ± 0.045 | 0.392 ± 0.038 | 0.489 ± 0.036 | 0.518 ± 0.039 |
| reach-v3_K4_transformer_seed0 | 0.1 | population |  | -0.063 ± 0.082 |  |  |  |  |  |
| reach-v3_K4_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.436 ± 0.052 | 0.578 ± 0.047 | 0.700 ± 0.040 | 0.777 ± 0.028 | 0.819 ± 0.022 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.426 ± 0.052 | 0.573 ± 0.048 | 0.698 ± 0.040 | 0.777 ± 0.028 | 0.819 ± 0.022 |
| reach-v3_K8_transformer_seed0 | 0.1 | population |  | 0.029 ± 0.108 |  |  |  |  |  |
| reach-v3_K8_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.554 ± 0.040 | 0.708 ± 0.026 | 0.838 ± 0.015 | 0.924 ± 0.007 | 0.961 ± 0.004 |
