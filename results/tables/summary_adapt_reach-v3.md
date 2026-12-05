# reach-v3: preference accuracy vs ground truth (acc_true), mean ± s.e. over unseen users


## low heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_gru_seed0 | 0.1 | ours_pop_prior | random |  | 0.785 ± 0.019 | 0.813 ± 0.012 | 0.848 ± 0.010 | 0.876 ± 0.006 | 0.886 ± 0.006 |
| reach-v3_K16_gru_seed0 | 0.1 | ours_zero_prior | random |  | 0.780 ± 0.020 | 0.810 ± 0.013 | 0.848 ± 0.010 | 0.876 ± 0.006 | 0.886 ± 0.006 |
| reach-v3_K16_gru_seed0 | 0.1 | population |  | 0.881 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_gru_seed0 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.760 ± 0.022 | 0.791 ± 0.014 | 0.826 ± 0.010 | 0.853 ± 0.008 | 0.864 ± 0.006 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.754 ± 0.023 | 0.789 ± 0.014 | 0.826 ± 0.010 | 0.853 ± 0.008 | 0.864 ± 0.006 |
| reach-v3_K16_mlp_seed0 | 0.1 | population |  | 0.865 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_mlp_seed0 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.774 ± 0.018 | 0.804 ± 0.012 | 0.834 ± 0.010 | 0.864 ± 0.006 | 0.875 ± 0.006 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.768 ± 0.018 | 0.801 ± 0.012 | 0.833 ± 0.010 | 0.864 ± 0.006 | 0.875 ± 0.006 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.865 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.811 ± 0.020 | 0.846 ± 0.014 | 0.880 ± 0.009 | 0.915 ± 0.005 | 0.929 ± 0.004 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.804 ± 0.020 | 0.843 ± 0.014 | 0.879 ± 0.009 | 0.915 ± 0.005 | 0.929 ± 0.004 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.908 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_pop_prior | random |  | 0.835 ± 0.019 | 0.870 ± 0.010 | 0.899 ± 0.008 | 0.915 ± 0.009 | 0.937 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_zero_prior | random |  | 0.826 ± 0.020 | 0.868 ± 0.010 | 0.899 ± 0.008 | 0.915 ± 0.009 | 0.937 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | population |  | 0.909 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed1 | 0.1 | psi_oracle | random |  | 0.780 ± 0.019 | 0.840 ± 0.009 | 0.881 ± 0.006 | 0.901 ± 0.008 | 0.932 ± 0.004 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_pop_prior | random |  | 0.837 ± 0.017 | 0.854 ± 0.012 | 0.883 ± 0.011 | 0.921 ± 0.007 | 0.938 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_zero_prior | random |  | 0.832 ± 0.017 | 0.852 ± 0.012 | 0.882 ± 0.011 | 0.921 ± 0.007 | 0.938 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | population |  | 0.909 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed2 | 0.1 | psi_oracle | random |  | 0.789 ± 0.016 | 0.820 ± 0.010 | 0.859 ± 0.009 | 0.906 ± 0.006 | 0.932 ± 0.004 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_pop_prior | random |  | 0.859 ± 0.013 | 0.874 ± 0.012 | 0.886 ± 0.007 | 0.922 ± 0.006 | 0.941 ± 0.004 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_zero_prior | random |  | 0.854 ± 0.013 | 0.871 ± 0.012 | 0.886 ± 0.007 | 0.922 ± 0.006 | 0.941 ± 0.004 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | population |  | 0.909 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed3 | 0.1 | psi_oracle | random |  | 0.797 ± 0.013 | 0.834 ± 0.013 | 0.866 ± 0.007 | 0.908 ± 0.005 | 0.934 ± 0.003 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_pop_prior | random |  | 0.827 ± 0.013 | 0.834 ± 0.011 | 0.878 ± 0.009 | 0.915 ± 0.007 | 0.935 ± 0.003 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_zero_prior | random |  | 0.820 ± 0.013 | 0.830 ± 0.011 | 0.878 ± 0.009 | 0.915 ± 0.007 | 0.935 ± 0.003 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | population |  | 0.908 ± 0.008 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed4 | 0.1 | psi_oracle | random |  | 0.766 ± 0.015 | 0.804 ± 0.011 | 0.854 ± 0.008 | 0.902 ± 0.006 | 0.927 ± 0.003 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | ensemble_variance |  | 0.775 ± 0.021 | 0.833 ± 0.009 | 0.847 ± 0.009 | 0.877 ± 0.006 | 0.886 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | entropy |  | 0.775 ± 0.021 | 0.808 ± 0.014 | 0.847 ± 0.008 | 0.875 ± 0.007 | 0.889 ± 0.007 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.775 ± 0.021 | 0.804 ± 0.016 | 0.845 ± 0.010 | 0.873 ± 0.006 | 0.882 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | ensemble_variance |  | 0.770 ± 0.021 | 0.831 ± 0.009 | 0.847 ± 0.009 | 0.877 ± 0.006 | 0.886 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | entropy |  | 0.770 ± 0.021 | 0.806 ± 0.014 | 0.846 ± 0.008 | 0.875 ± 0.007 | 0.889 ± 0.007 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.770 ± 0.021 | 0.802 ± 0.016 | 0.845 ± 0.011 | 0.873 ± 0.006 | 0.882 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 0.1 | population |  | 0.872 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K16_transformer_seed0 | 1 | ours_pop_prior | random |  | 0.832 ± 0.015 | 0.855 ± 0.012 | 0.869 ± 0.008 | 0.883 ± 0.006 | 0.888 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 1 | ours_zero_prior | random |  | 0.806 ± 0.019 | 0.842 ± 0.014 | 0.865 ± 0.008 | 0.882 ± 0.006 | 0.887 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 1 | population |  | 0.872 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 1 | psi_oracle | random |  | 0.782 ± 0.019 | 0.837 ± 0.014 | 0.881 ± 0.010 | 0.918 ± 0.005 | 0.931 ± 0.003 |
| reach-v3_K16_transformer_seed0 | 10 | ours_pop_prior | random |  | 0.874 ± 0.006 | 0.876 ± 0.006 | 0.878 ± 0.005 | 0.883 ± 0.005 | 0.887 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 10 | ours_zero_prior | random |  | 0.816 ± 0.019 | 0.864 ± 0.012 | 0.877 ± 0.006 | 0.883 ± 0.005 | 0.887 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 10 | population |  | 0.872 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 10 | psi_oracle | random |  | 0.799 ± 0.017 | 0.857 ± 0.016 | 0.895 ± 0.011 | 0.921 ± 0.007 | 0.933 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 100 | ours_pop_prior | random |  | 0.872 ± 0.006 | 0.872 ± 0.006 | 0.873 ± 0.006 | 0.874 ± 0.006 | 0.876 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 100 | ours_zero_prior | random |  | 0.816 ± 0.020 | 0.863 ± 0.011 | 0.872 ± 0.006 | 0.874 ± 0.006 | 0.876 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 100 | population |  | 0.872 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 100 | psi_oracle | random |  | 0.801 ± 0.017 | 0.860 ± 0.016 | 0.892 ± 0.012 | 0.909 ± 0.009 | 0.917 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | ensemble_variance |  | 0.775 ± 0.021 | 0.815 ± 0.014 | 0.862 ± 0.011 | 0.883 ± 0.007 | 0.893 ± 0.006 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | entropy |  | 0.775 ± 0.021 | 0.821 ± 0.015 | 0.852 ± 0.013 | 0.877 ± 0.010 | 0.885 ± 0.007 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | random |  | 0.775 ± 0.021 | 0.804 ± 0.016 | 0.845 ± 0.010 | 0.873 ± 0.006 | 0.882 ± 0.006 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | ensemble_variance |  | 0.770 ± 0.021 | 0.813 ± 0.014 | 0.862 ± 0.011 | 0.883 ± 0.007 | 0.893 ± 0.006 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | entropy |  | 0.770 ± 0.021 | 0.819 ± 0.015 | 0.852 ± 0.013 | 0.877 ± 0.011 | 0.885 ± 0.007 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | random |  | 0.770 ± 0.021 | 0.802 ± 0.016 | 0.845 ± 0.011 | 0.873 ± 0.006 | 0.882 ± 0.006 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | population |  | 0.872 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0_repair | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_pop_prior | random |  | 0.809 ± 0.017 | 0.840 ± 0.008 | 0.860 ± 0.008 | 0.874 ± 0.008 | 0.887 ± 0.006 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_zero_prior | random |  | 0.805 ± 0.018 | 0.839 ± 0.008 | 0.860 ± 0.008 | 0.874 ± 0.008 | 0.888 ± 0.006 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | population |  | 0.862 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed1_repair | 0.1 | psi_oracle | random |  | 0.780 ± 0.019 | 0.840 ± 0.009 | 0.881 ± 0.006 | 0.901 ± 0.008 | 0.932 ± 0.004 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_pop_prior | random |  | 0.805 ± 0.015 | 0.819 ± 0.010 | 0.842 ± 0.009 | 0.872 ± 0.007 | 0.881 ± 0.006 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_zero_prior | random |  | 0.803 ± 0.016 | 0.818 ± 0.010 | 0.842 ± 0.009 | 0.872 ± 0.007 | 0.881 ± 0.006 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | population |  | 0.862 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_transformer_seed2_repair | 0.1 | psi_oracle | random |  | 0.789 ± 0.016 | 0.820 ± 0.010 | 0.859 ± 0.009 | 0.906 ± 0.006 | 0.932 ± 0.004 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_pop_prior | random |  | 0.823 ± 0.014 | 0.828 ± 0.012 | 0.846 ± 0.007 | 0.879 ± 0.007 | 0.889 ± 0.006 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_zero_prior | random |  | 0.819 ± 0.014 | 0.826 ± 0.012 | 0.846 ± 0.007 | 0.879 ± 0.007 | 0.890 ± 0.006 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | population |  | 0.869 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed3_repair | 0.1 | psi_oracle | random |  | 0.797 ± 0.013 | 0.834 ± 0.013 | 0.866 ± 0.007 | 0.908 ± 0.005 | 0.934 ± 0.003 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_pop_prior | random |  | 0.810 ± 0.014 | 0.825 ± 0.010 | 0.850 ± 0.009 | 0.875 ± 0.006 | 0.889 ± 0.006 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_zero_prior | random |  | 0.807 ± 0.014 | 0.823 ± 0.010 | 0.850 ± 0.009 | 0.875 ± 0.006 | 0.888 ± 0.006 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | population |  | 0.867 ± 0.007 |  |  |  |  |  |
| reach-v3_K16_transformer_seed4_repair | 0.1 | psi_oracle | random |  | 0.766 ± 0.015 | 0.804 ± 0.011 | 0.854 ± 0.008 | 0.902 ± 0.006 | 0.927 ± 0.003 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.731 ± 0.019 | 0.731 ± 0.016 | 0.762 ± 0.011 | 0.775 ± 0.008 | 0.787 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.861 ± 0.007 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.699 ± 0.019 | 0.720 ± 0.016 | 0.759 ± 0.011 | 0.775 ± 0.008 | 0.787 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_finetune_last | random |  | 0.749 ± 0.015 | 0.761 ± 0.009 | 0.773 ± 0.008 | 0.779 ± 0.008 | 0.787 ± 0.006 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_population |  | 0.860 ± 0.007 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.718 ± 0.018 | 0.749 ± 0.010 | 0.770 ± 0.008 | 0.778 ± 0.008 | 0.787 ± 0.006 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_finetune_last | random |  | 0.780 ± 0.014 | 0.772 ± 0.010 | 0.766 ± 0.011 | 0.775 ± 0.005 | 0.781 ± 0.006 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_population |  | 0.871 ± 0.006 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.751 ± 0.015 | 0.759 ± 0.010 | 0.760 ± 0.011 | 0.774 ± 0.005 | 0.781 ± 0.006 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.763 ± 0.019 | 0.788 ± 0.012 | 0.832 ± 0.009 | 0.857 ± 0.007 | 0.867 ± 0.006 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.759 ± 0.019 | 0.786 ± 0.012 | 0.832 ± 0.009 | 0.857 ± 0.007 | 0.867 ± 0.006 |
| reach-v3_K32_transformer_seed0 | 0.1 | population |  | 0.866 ± 0.007 |  |  |  |  |  |
| reach-v3_K32_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.615 ± 0.012 | 0.651 ± 0.011 | 0.706 ± 0.007 | 0.740 ± 0.005 | 0.753 ± 0.005 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.614 ± 0.012 | 0.651 ± 0.011 | 0.706 ± 0.007 | 0.740 ± 0.005 | 0.753 ± 0.005 |
| reach-v3_K4_transformer_seed0 | 0.1 | population |  | 0.734 ± 0.005 |  |  |  |  |  |
| reach-v3_K4_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.815 ± 0.017 | 0.851 ± 0.010 | 0.862 ± 0.007 | 0.875 ± 0.006 | 0.879 ± 0.005 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.813 ± 0.017 | 0.851 ± 0.011 | 0.862 ± 0.007 | 0.875 ± 0.006 | 0.879 ± 0.005 |
| reach-v3_K8_transformer_seed0 | 0.1 | population |  | 0.867 ± 0.006 |  |  |  |  |  |
| reach-v3_K8_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.746 ± 0.019 | 0.803 ± 0.014 | 0.853 ± 0.010 | 0.895 ± 0.004 | 0.919 ± 0.003 |

## medium heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_gru_seed0 | 0.1 | ours_pop_prior | random |  | 0.772 ± 0.015 | 0.797 ± 0.016 | 0.848 ± 0.010 | 0.881 ± 0.007 | 0.894 ± 0.007 |
| reach-v3_K16_gru_seed0 | 0.1 | ours_zero_prior | random |  | 0.768 ± 0.015 | 0.795 ± 0.016 | 0.848 ± 0.010 | 0.881 ± 0.007 | 0.894 ± 0.007 |
| reach-v3_K16_gru_seed0 | 0.1 | population |  | 0.822 ± 0.005 |  |  |  |  |  |
| reach-v3_K16_gru_seed0 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.770 ± 0.015 | 0.788 ± 0.018 | 0.833 ± 0.011 | 0.867 ± 0.008 | 0.877 ± 0.008 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.766 ± 0.016 | 0.787 ± 0.018 | 0.832 ± 0.011 | 0.867 ± 0.008 | 0.877 ± 0.008 |
| reach-v3_K16_mlp_seed0 | 0.1 | population |  | 0.818 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_mlp_seed0 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.765 ± 0.013 | 0.791 ± 0.015 | 0.840 ± 0.011 | 0.876 ± 0.007 | 0.886 ± 0.008 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.760 ± 0.014 | 0.790 ± 0.015 | 0.840 ± 0.011 | 0.876 ± 0.007 | 0.886 ± 0.008 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.806 ± 0.005 |  |  |  |  |  |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.798 ± 0.013 | 0.819 ± 0.015 | 0.873 ± 0.011 | 0.915 ± 0.006 | 0.931 ± 0.006 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.794 ± 0.013 | 0.818 ± 0.015 | 0.873 ± 0.011 | 0.915 ± 0.006 | 0.931 ± 0.006 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.825 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_pop_prior | random |  | 0.797 ± 0.012 | 0.838 ± 0.012 | 0.875 ± 0.011 | 0.912 ± 0.006 | 0.935 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_zero_prior | random |  | 0.793 ± 0.013 | 0.837 ± 0.012 | 0.875 ± 0.011 | 0.912 ± 0.006 | 0.935 ± 0.006 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | population |  | 0.826 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed1 | 0.1 | psi_oracle | random |  | 0.774 ± 0.014 | 0.816 ± 0.010 | 0.854 ± 0.010 | 0.902 ± 0.004 | 0.931 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_pop_prior | random |  | 0.804 ± 0.015 | 0.831 ± 0.011 | 0.874 ± 0.009 | 0.912 ± 0.007 | 0.929 ± 0.007 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_zero_prior | random |  | 0.796 ± 0.017 | 0.829 ± 0.011 | 0.873 ± 0.009 | 0.912 ± 0.007 | 0.929 ± 0.007 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | population |  | 0.827 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed2 | 0.1 | psi_oracle | random |  | 0.778 ± 0.020 | 0.813 ± 0.012 | 0.852 ± 0.009 | 0.903 ± 0.005 | 0.927 ± 0.003 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_pop_prior | random |  | 0.796 ± 0.020 | 0.829 ± 0.014 | 0.876 ± 0.010 | 0.906 ± 0.008 | 0.929 ± 0.006 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_zero_prior | random |  | 0.792 ± 0.020 | 0.827 ± 0.014 | 0.875 ± 0.010 | 0.906 ± 0.008 | 0.929 ± 0.006 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | population |  | 0.826 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed3 | 0.1 | psi_oracle | random |  | 0.776 ± 0.019 | 0.812 ± 0.013 | 0.863 ± 0.009 | 0.897 ± 0.006 | 0.926 ± 0.004 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_pop_prior | random |  | 0.782 ± 0.018 | 0.826 ± 0.014 | 0.872 ± 0.010 | 0.901 ± 0.008 | 0.931 ± 0.004 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_zero_prior | random |  | 0.774 ± 0.019 | 0.824 ± 0.015 | 0.872 ± 0.010 | 0.901 ± 0.008 | 0.931 ± 0.004 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | population |  | 0.825 ± 0.006 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed4 | 0.1 | psi_oracle | random |  | 0.764 ± 0.014 | 0.801 ± 0.014 | 0.853 ± 0.009 | 0.892 ± 0.007 | 0.927 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | ensemble_variance |  | 0.782 ± 0.012 | 0.811 ± 0.010 | 0.836 ± 0.009 | 0.871 ± 0.009 | 0.887 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | entropy |  | 0.782 ± 0.012 | 0.811 ± 0.011 | 0.851 ± 0.010 | 0.883 ± 0.008 | 0.893 ± 0.007 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.782 ± 0.012 | 0.806 ± 0.014 | 0.848 ± 0.009 | 0.880 ± 0.008 | 0.891 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | ensemble_variance |  | 0.777 ± 0.012 | 0.810 ± 0.010 | 0.835 ± 0.009 | 0.871 ± 0.009 | 0.887 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | entropy |  | 0.777 ± 0.012 | 0.809 ± 0.012 | 0.850 ± 0.010 | 0.882 ± 0.008 | 0.893 ± 0.007 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.777 ± 0.012 | 0.804 ± 0.014 | 0.848 ± 0.009 | 0.880 ± 0.008 | 0.891 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 0.1 | population |  | 0.812 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 1 | ours_pop_prior | random |  | 0.822 ± 0.007 | 0.838 ± 0.008 | 0.862 ± 0.008 | 0.883 ± 0.008 | 0.892 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 1 | ours_zero_prior | random |  | 0.807 ± 0.008 | 0.827 ± 0.009 | 0.861 ± 0.008 | 0.884 ± 0.008 | 0.892 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 1 | population |  | 0.812 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 1 | psi_oracle | random |  | 0.804 ± 0.011 | 0.838 ± 0.014 | 0.883 ± 0.010 | 0.920 ± 0.006 | 0.935 ± 0.005 |
| reach-v3_K16_transformer_seed0 | 10 | ours_pop_prior | random |  | 0.817 ± 0.005 | 0.823 ± 0.005 | 0.833 ± 0.005 | 0.852 ± 0.005 | 0.869 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 10 | ours_zero_prior | random |  | 0.808 ± 0.008 | 0.821 ± 0.007 | 0.840 ± 0.005 | 0.857 ± 0.006 | 0.872 ± 0.006 |
| reach-v3_K16_transformer_seed0 | 10 | population |  | 0.812 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 10 | psi_oracle | random |  | 0.820 ± 0.011 | 0.855 ± 0.012 | 0.891 ± 0.011 | 0.919 ± 0.009 | 0.932 ± 0.008 |
| reach-v3_K16_transformer_seed0 | 100 | ours_pop_prior | random |  | 0.812 ± 0.004 | 0.813 ± 0.004 | 0.814 ± 0.004 | 0.817 ± 0.004 | 0.822 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 100 | ours_zero_prior | random |  | 0.802 ± 0.008 | 0.810 ± 0.007 | 0.819 ± 0.004 | 0.823 ± 0.004 | 0.829 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 100 | population |  | 0.812 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 100 | psi_oracle | random |  | 0.819 ± 0.012 | 0.853 ± 0.014 | 0.885 ± 0.012 | 0.903 ± 0.012 | 0.911 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | ensemble_variance |  | 0.782 ± 0.012 | 0.805 ± 0.011 | 0.856 ± 0.009 | 0.882 ± 0.009 | 0.894 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | entropy |  | 0.782 ± 0.012 | 0.814 ± 0.010 | 0.834 ± 0.011 | 0.879 ± 0.008 | 0.894 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | random |  | 0.782 ± 0.012 | 0.806 ± 0.014 | 0.848 ± 0.009 | 0.880 ± 0.008 | 0.891 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | ensemble_variance |  | 0.777 ± 0.012 | 0.803 ± 0.011 | 0.856 ± 0.009 | 0.882 ± 0.009 | 0.894 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | entropy |  | 0.777 ± 0.012 | 0.813 ± 0.010 | 0.834 ± 0.011 | 0.878 ± 0.008 | 0.894 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | random |  | 0.777 ± 0.012 | 0.804 ± 0.014 | 0.848 ± 0.009 | 0.880 ± 0.008 | 0.891 ± 0.008 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | population |  | 0.812 ± 0.004 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0_repair | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_pop_prior | random |  | 0.778 ± 0.012 | 0.822 ± 0.010 | 0.853 ± 0.009 | 0.878 ± 0.008 | 0.892 ± 0.008 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_zero_prior | random |  | 0.775 ± 0.013 | 0.821 ± 0.010 | 0.853 ± 0.009 | 0.878 ± 0.008 | 0.892 ± 0.008 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | population |  | 0.802 ± 0.005 |  |  |  |  |  |
| reach-v3_K16_transformer_seed1_repair | 0.1 | psi_oracle | random |  | 0.774 ± 0.014 | 0.816 ± 0.010 | 0.854 ± 0.010 | 0.902 ± 0.004 | 0.931 ± 0.005 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_pop_prior | random |  | 0.786 ± 0.015 | 0.815 ± 0.010 | 0.849 ± 0.007 | 0.875 ± 0.008 | 0.884 ± 0.008 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_zero_prior | random |  | 0.783 ± 0.016 | 0.815 ± 0.010 | 0.849 ± 0.007 | 0.875 ± 0.008 | 0.884 ± 0.008 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | population |  | 0.810 ± 0.005 |  |  |  |  |  |
| reach-v3_K16_transformer_seed2_repair | 0.1 | psi_oracle | random |  | 0.778 ± 0.020 | 0.813 ± 0.012 | 0.852 ± 0.009 | 0.903 ± 0.005 | 0.927 ± 0.003 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_pop_prior | random |  | 0.775 ± 0.019 | 0.798 ± 0.013 | 0.848 ± 0.011 | 0.871 ± 0.009 | 0.891 ± 0.007 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_zero_prior | random |  | 0.772 ± 0.020 | 0.797 ± 0.013 | 0.847 ± 0.011 | 0.871 ± 0.009 | 0.891 ± 0.007 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | population |  | 0.806 ± 0.005 |  |  |  |  |  |
| reach-v3_K16_transformer_seed3_repair | 0.1 | psi_oracle | random |  | 0.776 ± 0.019 | 0.812 ± 0.013 | 0.863 ± 0.009 | 0.897 ± 0.006 | 0.926 ± 0.004 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_pop_prior | random |  | 0.786 ± 0.011 | 0.823 ± 0.012 | 0.851 ± 0.009 | 0.873 ± 0.009 | 0.891 ± 0.007 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_zero_prior | random |  | 0.782 ± 0.012 | 0.822 ± 0.012 | 0.851 ± 0.009 | 0.873 ± 0.009 | 0.891 ± 0.007 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | population |  | 0.808 ± 0.005 |  |  |  |  |  |
| reach-v3_K16_transformer_seed4_repair | 0.1 | psi_oracle | random |  | 0.764 ± 0.014 | 0.801 ± 0.014 | 0.853 ± 0.009 | 0.892 ± 0.007 | 0.927 ± 0.004 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.724 ± 0.013 | 0.728 ± 0.014 | 0.762 ± 0.009 | 0.772 ± 0.007 | 0.784 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.810 ± 0.006 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.697 ± 0.013 | 0.718 ± 0.014 | 0.759 ± 0.009 | 0.771 ± 0.007 | 0.784 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_finetune_last | random |  | 0.710 ± 0.017 | 0.732 ± 0.012 | 0.741 ± 0.010 | 0.761 ± 0.008 | 0.778 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_population |  | 0.809 ± 0.007 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.685 ± 0.017 | 0.724 ± 0.012 | 0.738 ± 0.010 | 0.761 ± 0.008 | 0.778 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_finetune_last | random |  | 0.739 ± 0.009 | 0.747 ± 0.011 | 0.764 ± 0.008 | 0.769 ± 0.007 | 0.778 ± 0.007 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_population |  | 0.816 ± 0.005 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.710 ± 0.011 | 0.735 ± 0.011 | 0.759 ± 0.008 | 0.768 ± 0.007 | 0.777 ± 0.007 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.753 ± 0.017 | 0.776 ± 0.016 | 0.831 ± 0.011 | 0.868 ± 0.007 | 0.880 ± 0.007 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.749 ± 0.017 | 0.775 ± 0.016 | 0.830 ± 0.011 | 0.868 ± 0.007 | 0.880 ± 0.007 |
| reach-v3_K32_transformer_seed0 | 0.1 | population |  | 0.806 ± 0.005 |  |  |  |  |  |
| reach-v3_K32_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.625 ± 0.016 | 0.660 ± 0.015 | 0.709 ± 0.011 | 0.739 ± 0.011 | 0.754 ± 0.009 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.624 ± 0.016 | 0.659 ± 0.015 | 0.709 ± 0.011 | 0.739 ± 0.011 | 0.754 ± 0.009 |
| reach-v3_K4_transformer_seed0 | 0.1 | population |  | 0.723 ± 0.010 |  |  |  |  |  |
| reach-v3_K4_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.805 ± 0.009 | 0.828 ± 0.009 | 0.851 ± 0.008 | 0.871 ± 0.008 | 0.880 ± 0.008 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.805 ± 0.009 | 0.829 ± 0.009 | 0.852 ± 0.008 | 0.871 ± 0.008 | 0.880 ± 0.008 |
| reach-v3_K8_transformer_seed0 | 0.1 | population |  | 0.811 ± 0.004 |  |  |  |  |  |
| reach-v3_K8_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.772 ± 0.015 | 0.799 ± 0.017 | 0.857 ± 0.010 | 0.904 ± 0.004 | 0.928 ± 0.004 |

## high heterogeneity

| run | l2 | method | strategy | B=0 | B=5 | B=10 | B=20 | B=50 | B=100 |
|---|---|---|---|---|---|---|---|---|---|
| reach-v3_K16_gru_seed0 | 0.1 | ours_pop_prior | random |  | 0.696 ± 0.021 | 0.750 ± 0.015 | 0.810 ± 0.011 | 0.844 ± 0.010 | 0.862 ± 0.008 |
| reach-v3_K16_gru_seed0 | 0.1 | ours_zero_prior | random |  | 0.694 ± 0.021 | 0.750 ± 0.015 | 0.810 ± 0.011 | 0.844 ± 0.010 | 0.862 ± 0.008 |
| reach-v3_K16_gru_seed0 | 0.1 | population |  | 0.508 ± 0.042 |  |  |  |  |  |
| reach-v3_K16_gru_seed0 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.679 ± 0.019 | 0.731 ± 0.014 | 0.783 ± 0.012 | 0.818 ± 0.011 | 0.832 ± 0.010 |
| reach-v3_K16_mlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.679 ± 0.019 | 0.732 ± 0.014 | 0.783 ± 0.012 | 0.818 ± 0.011 | 0.832 ± 0.010 |
| reach-v3_K16_mlp_seed0 | 0.1 | population |  | 0.502 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_mlp_seed0 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_pop_prior | random |  | 0.691 ± 0.020 | 0.744 ± 0.013 | 0.797 ± 0.011 | 0.831 ± 0.010 | 0.847 ± 0.009 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | ours_zero_prior | random |  | 0.689 ± 0.020 | 0.744 ± 0.013 | 0.796 ± 0.011 | 0.831 ± 0.010 | 0.847 ± 0.009 |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | population |  | 0.512 ± 0.040 |  |  |  |  |  |
| reach-v3_K16_prefmmt_seed0_d64 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_pop_prior | random |  | 0.721 ± 0.016 | 0.783 ± 0.013 | 0.847 ± 0.010 | 0.900 ± 0.007 | 0.927 ± 0.005 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | ours_zero_prior | random |  | 0.719 ± 0.016 | 0.783 ± 0.013 | 0.847 ± 0.010 | 0.899 ± 0.007 | 0.927 ± 0.005 |
| reach-v3_K16_statsmlp_seed0 | 0.1 | population |  | 0.525 ± 0.044 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed0 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_pop_prior | random |  | 0.708 ± 0.019 | 0.801 ± 0.017 | 0.848 ± 0.011 | 0.897 ± 0.008 | 0.920 ± 0.007 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | ours_zero_prior | random |  | 0.708 ± 0.020 | 0.800 ± 0.017 | 0.848 ± 0.011 | 0.897 ± 0.008 | 0.920 ± 0.007 |
| reach-v3_K16_statsmlp_seed1 | 0.1 | population |  | 0.524 ± 0.044 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed1 | 0.1 | psi_oracle | random |  | 0.711 ± 0.015 | 0.796 ± 0.016 | 0.843 ± 0.008 | 0.900 ± 0.006 | 0.928 ± 0.004 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_pop_prior | random |  | 0.727 ± 0.013 | 0.809 ± 0.013 | 0.861 ± 0.008 | 0.902 ± 0.007 | 0.924 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | ours_zero_prior | random |  | 0.728 ± 0.013 | 0.809 ± 0.013 | 0.861 ± 0.008 | 0.902 ± 0.007 | 0.925 ± 0.005 |
| reach-v3_K16_statsmlp_seed2 | 0.1 | population |  | 0.524 ± 0.044 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed2 | 0.1 | psi_oracle | random |  | 0.728 ± 0.013 | 0.804 ± 0.011 | 0.863 ± 0.007 | 0.902 ± 0.005 | 0.930 ± 0.002 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_pop_prior | random |  | 0.723 ± 0.022 | 0.790 ± 0.016 | 0.851 ± 0.010 | 0.903 ± 0.005 | 0.924 ± 0.005 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | ours_zero_prior | random |  | 0.721 ± 0.023 | 0.790 ± 0.016 | 0.851 ± 0.010 | 0.903 ± 0.005 | 0.924 ± 0.005 |
| reach-v3_K16_statsmlp_seed3 | 0.1 | population |  | 0.524 ± 0.044 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed3 | 0.1 | psi_oracle | random |  | 0.716 ± 0.019 | 0.781 ± 0.016 | 0.844 ± 0.008 | 0.903 ± 0.003 | 0.929 ± 0.003 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_pop_prior | random |  | 0.718 ± 0.017 | 0.786 ± 0.015 | 0.847 ± 0.011 | 0.902 ± 0.007 | 0.928 ± 0.005 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | ours_zero_prior | random |  | 0.715 ± 0.017 | 0.784 ± 0.014 | 0.847 ± 0.011 | 0.901 ± 0.007 | 0.928 ± 0.005 |
| reach-v3_K16_statsmlp_seed4 | 0.1 | population |  | 0.525 ± 0.044 |  |  |  |  |  |
| reach-v3_K16_statsmlp_seed4 | 0.1 | psi_oracle | random |  | 0.719 ± 0.015 | 0.787 ± 0.013 | 0.839 ± 0.010 | 0.900 ± 0.006 | 0.928 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | ensemble_variance |  | 0.688 ± 0.017 | 0.738 ± 0.018 | 0.791 ± 0.014 | 0.832 ± 0.010 | 0.850 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | entropy |  | 0.688 ± 0.017 | 0.753 ± 0.017 | 0.797 ± 0.012 | 0.840 ± 0.010 | 0.856 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.688 ± 0.017 | 0.742 ± 0.016 | 0.798 ± 0.012 | 0.837 ± 0.010 | 0.855 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | ensemble_variance |  | 0.689 ± 0.017 | 0.739 ± 0.018 | 0.791 ± 0.014 | 0.832 ± 0.010 | 0.850 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | entropy |  | 0.689 ± 0.017 | 0.753 ± 0.017 | 0.798 ± 0.012 | 0.839 ± 0.010 | 0.856 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.689 ± 0.017 | 0.743 ± 0.016 | 0.798 ± 0.012 | 0.837 ± 0.010 | 0.855 ± 0.009 |
| reach-v3_K16_transformer_seed0 | 0.1 | population |  | 0.513 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K16_transformer_seed0 | 1 | ours_pop_prior | random |  | 0.683 ± 0.019 | 0.730 ± 0.018 | 0.783 ± 0.015 | 0.821 ± 0.013 | 0.843 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 1 | ours_zero_prior | random |  | 0.678 ± 0.020 | 0.732 ± 0.019 | 0.784 ± 0.015 | 0.821 ± 0.013 | 0.843 ± 0.010 |
| reach-v3_K16_transformer_seed0 | 1 | population |  | 0.513 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 1 | psi_oracle | random |  | 0.727 ± 0.017 | 0.789 ± 0.013 | 0.847 ± 0.011 | 0.904 ± 0.006 | 0.932 ± 0.004 |
| reach-v3_K16_transformer_seed0 | 10 | ours_pop_prior | random |  | 0.553 ± 0.036 | 0.659 ± 0.020 | 0.707 ± 0.017 | 0.767 ± 0.015 | 0.802 ± 0.013 |
| reach-v3_K16_transformer_seed0 | 10 | ours_zero_prior | random |  | 0.645 ± 0.022 | 0.688 ± 0.021 | 0.730 ± 0.018 | 0.771 ± 0.016 | 0.804 ± 0.015 |
| reach-v3_K16_transformer_seed0 | 10 | population |  | 0.513 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 10 | psi_oracle | random |  | 0.717 ± 0.018 | 0.771 ± 0.017 | 0.826 ± 0.013 | 0.879 ± 0.010 | 0.911 ± 0.007 |
| reach-v3_K16_transformer_seed0 | 100 | ours_pop_prior | random |  | 0.514 ± 0.041 | 0.514 ± 0.041 | 0.515 ± 0.042 | 0.535 ± 0.037 | 0.655 ± 0.023 |
| reach-v3_K16_transformer_seed0 | 100 | ours_zero_prior | random |  | 0.632 ± 0.023 | 0.663 ± 0.022 | 0.676 ± 0.020 | 0.703 ± 0.017 | 0.728 ± 0.015 |
| reach-v3_K16_transformer_seed0 | 100 | population |  | 0.513 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0 | 100 | psi_oracle | random |  | 0.711 ± 0.019 | 0.756 ± 0.018 | 0.804 ± 0.014 | 0.840 ± 0.013 | 0.868 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | ensemble_variance |  | 0.688 ± 0.017 | 0.739 ± 0.017 | 0.790 ± 0.014 | 0.835 ± 0.011 | 0.852 ± 0.010 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | entropy |  | 0.688 ± 0.017 | 0.733 ± 0.016 | 0.783 ± 0.014 | 0.832 ± 0.011 | 0.848 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_pop_prior | random |  | 0.688 ± 0.017 | 0.742 ± 0.016 | 0.798 ± 0.012 | 0.837 ± 0.010 | 0.855 ± 0.009 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | ensemble_variance |  | 0.689 ± 0.017 | 0.739 ± 0.017 | 0.790 ± 0.014 | 0.835 ± 0.011 | 0.852 ± 0.010 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | entropy |  | 0.689 ± 0.017 | 0.733 ± 0.016 | 0.783 ± 0.014 | 0.832 ± 0.011 | 0.848 ± 0.011 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | ours_zero_prior | random |  | 0.689 ± 0.017 | 0.743 ± 0.016 | 0.798 ± 0.012 | 0.837 ± 0.010 | 0.855 ± 0.009 |
| reach-v3_K16_transformer_seed0_repair | 0.1 | population |  | 0.513 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed0_repair | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_pop_prior | random |  | 0.682 ± 0.020 | 0.755 ± 0.016 | 0.807 ± 0.011 | 0.839 ± 0.009 | 0.855 ± 0.009 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | ours_zero_prior | random |  | 0.682 ± 0.020 | 0.755 ± 0.016 | 0.807 ± 0.011 | 0.839 ± 0.009 | 0.856 ± 0.009 |
| reach-v3_K16_transformer_seed1_repair | 0.1 | population |  | 0.516 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed1_repair | 0.1 | psi_oracle | random |  | 0.711 ± 0.015 | 0.796 ± 0.016 | 0.843 ± 0.008 | 0.900 ± 0.006 | 0.928 ± 0.004 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_pop_prior | random |  | 0.683 ± 0.018 | 0.749 ± 0.016 | 0.801 ± 0.014 | 0.839 ± 0.010 | 0.851 ± 0.008 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | ours_zero_prior | random |  | 0.683 ± 0.018 | 0.749 ± 0.016 | 0.802 ± 0.013 | 0.839 ± 0.010 | 0.851 ± 0.008 |
| reach-v3_K16_transformer_seed2_repair | 0.1 | population |  | 0.505 ± 0.040 |  |  |  |  |  |
| reach-v3_K16_transformer_seed2_repair | 0.1 | psi_oracle | random |  | 0.728 ± 0.013 | 0.804 ± 0.011 | 0.863 ± 0.007 | 0.902 ± 0.005 | 0.930 ± 0.002 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_pop_prior | random |  | 0.691 ± 0.022 | 0.759 ± 0.015 | 0.804 ± 0.010 | 0.840 ± 0.009 | 0.855 ± 0.008 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | ours_zero_prior | random |  | 0.691 ± 0.022 | 0.759 ± 0.015 | 0.804 ± 0.010 | 0.840 ± 0.009 | 0.855 ± 0.008 |
| reach-v3_K16_transformer_seed3_repair | 0.1 | population |  | 0.515 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed3_repair | 0.1 | psi_oracle | random |  | 0.716 ± 0.019 | 0.781 ± 0.016 | 0.844 ± 0.008 | 0.903 ± 0.003 | 0.929 ± 0.003 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_pop_prior | random |  | 0.700 ± 0.017 | 0.754 ± 0.015 | 0.806 ± 0.013 | 0.843 ± 0.010 | 0.857 ± 0.009 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | ours_zero_prior | random |  | 0.701 ± 0.017 | 0.755 ± 0.015 | 0.806 ± 0.012 | 0.843 ± 0.010 | 0.857 ± 0.009 |
| reach-v3_K16_transformer_seed4_repair | 0.1 | population |  | 0.516 ± 0.041 |  |  |  |  |  |
| reach-v3_K16_transformer_seed4_repair | 0.1 | psi_oracle | random |  | 0.719 ± 0.015 | 0.787 ± 0.013 | 0.839 ± 0.010 | 0.900 ± 0.006 | 0.928 ± 0.004 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_finetune_last | random |  | 0.637 ± 0.015 | 0.659 ± 0.013 | 0.687 ± 0.012 | 0.722 ± 0.009 | 0.743 ± 0.008 |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_population |  | 0.505 ± 0.041 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed0_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.638 ± 0.016 | 0.660 ± 0.013 | 0.687 ± 0.012 | 0.722 ± 0.009 | 0.743 ± 0.008 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_finetune_last | random |  | 0.599 ± 0.017 | 0.626 ± 0.017 | 0.666 ± 0.013 | 0.703 ± 0.011 | 0.733 ± 0.011 |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_population |  | 0.507 ± 0.041 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed1_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.599 ± 0.018 | 0.625 ± 0.018 | 0.665 ± 0.013 | 0.703 ± 0.011 | 0.733 ± 0.011 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_finetune_last | random |  | 0.635 ± 0.017 | 0.669 ± 0.016 | 0.698 ± 0.012 | 0.730 ± 0.009 | 0.746 ± 0.009 |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_population |  | 0.506 ± 0.041 |  |  |  |  |  |
| reach-v3_K1_prefmmt_pooled_seed2_d64 | 0.1 | pooled_scratch_last_layer | random |  | 0.637 ± 0.017 | 0.668 ± 0.016 | 0.699 ± 0.012 | 0.730 ± 0.009 | 0.746 ± 0.009 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.681 ± 0.019 | 0.738 ± 0.014 | 0.794 ± 0.011 | 0.830 ± 0.010 | 0.847 ± 0.009 |
| reach-v3_K32_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.680 ± 0.019 | 0.738 ± 0.014 | 0.794 ± 0.011 | 0.830 ± 0.010 | 0.847 ± 0.009 |
| reach-v3_K32_transformer_seed0 | 0.1 | population |  | 0.517 ± 0.041 |  |  |  |  |  |
| reach-v3_K32_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.572 ± 0.012 | 0.604 ± 0.016 | 0.634 ± 0.014 | 0.669 ± 0.014 | 0.680 ± 0.015 |
| reach-v3_K4_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.571 ± 0.012 | 0.605 ± 0.016 | 0.634 ± 0.014 | 0.669 ± 0.014 | 0.680 ± 0.015 |
| reach-v3_K4_transformer_seed0 | 0.1 | population |  | 0.482 ± 0.029 |  |  |  |  |  |
| reach-v3_K4_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_pop_prior | random |  | 0.666 ± 0.021 | 0.720 ± 0.020 | 0.770 ± 0.018 | 0.805 ± 0.014 | 0.827 ± 0.012 |
| reach-v3_K8_transformer_seed0 | 0.1 | ours_zero_prior | random |  | 0.662 ± 0.021 | 0.718 ± 0.020 | 0.769 ± 0.018 | 0.805 ± 0.014 | 0.827 ± 0.012 |
| reach-v3_K8_transformer_seed0 | 0.1 | population |  | 0.509 ± 0.041 |  |  |  |  |  |
| reach-v3_K8_transformer_seed0 | 0.1 | psi_oracle | random |  | 0.716 ± 0.017 | 0.778 ± 0.012 | 0.843 ± 0.008 | 0.897 ± 0.005 | 0.929 ± 0.003 |
