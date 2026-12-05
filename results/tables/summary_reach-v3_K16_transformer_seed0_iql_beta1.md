# reach-v3_K16_transformer_seed0_iql_beta1

```
variant                 B strategy          | gt reward (low/medium/high) | same users, population policy | success | gain vs population | n users
ref_scripted_expert    -1                   |   0.804 /   0.667 /   0.153 |   0.031 /  -0.032 /  -0.044 | 1.00 |  +0.773 /  +0.699 /  +0.197 | 20/20/20
ref_random             -1                   |  -1.567 /  -1.471 /  -0.092 |   0.031 /  -0.032 /  -0.044 | 0.00 |  -1.598 /  -1.439 /  -0.048 | 20/20/20
env_reward             -1                   |   0.424 /   0.351 /   0.089 |   0.031 /  -0.032 /  -0.044 | 0.80 |  +0.392 /  +0.383 /  +0.133 | 20/20/20
population              0                   |   0.031 /  -0.032 /  -0.044 |   0.031 /  -0.032 /  -0.044 | 0.60 |  +0.000 /  +0.000 /  +0.000 | 20/20/20
prefmmt_pooled          0                   |   0.752 /   0.587 /   0.227 |   0.031 /  -0.032 /  -0.044 | 0.90 |  +0.720 /  +0.619 /  +0.270 | 20/20/20
ours                  100 random            |     nan /     nan /  -0.407 |     nan /     nan /  -0.254 | 0.58 |    +nan /    +nan /  -0.153 | 0/0/5
```
