# Rater agreement

Rulebook sha256 1955773b782d.

Consistency of rated changes: 627 of 694 (0.903); 378 with no difference in the majority rule features.

## Overall

| items | pooled Fleiss' kappa (n) | mean of the features' Fleiss' kappas | same feature set, all raters (n) |
|---|---|---|---|
| rule | 0.958 (7407) | 0.909 | 0.764 (823) |
| change | 0.850 (6246) | 0.821 | 0.617 (694) |

| items | raters | agreement (pooled) | Cohen's kappa (pooled) | same feature set |
|---|---|---|---|---|
| rule | deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 0.976 | 0.952 | 0.814 |
| rule | deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.977 | 0.954 | 0.826 |
| rule | zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.984 | 0.968 | 0.868 |
| change | deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 0.952 | 0.831 | 0.713 |
| change | deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.960 | 0.866 | 0.733 |
| change | zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.958 | 0.852 | 0.720 |

## Per feature

| items | feature | Fleiss' kappa (n) | pairwise agreement | Cohen's kappa |
|---|---|---|---|---|
| rule | fixed standard | 0.738 (823) | 0.961 / 0.962 / 0.977 | 0.699 / 0.724 / 0.800 |
| rule | relative standard | 0.923 (823) | 0.970 / 0.973 / 0.972 | 0.917 / 0.927 / 0.926 |
| rule | graded amount | 0.993 (823) | 1.000 / 0.999 / 0.999 | 1.000 / 0.989 / 0.989 |
| rule | flat amount | 0.910 (823) | 0.985 / 0.991 / 0.987 | 0.891 / 0.939 / 0.897 |
| rule | limit on amount | 0.901 (823) | 0.942 / 0.942 / 0.973 | 0.880 / 0.880 / 0.944 |
| rule | round dependence | 0.909 (823) | 0.981 / 0.979 / 0.987 | 0.901 / 0.894 / 0.932 |
| rule | switching dependence | 0.902 (823) | 0.951 / 0.949 / 0.966 | 0.892 / 0.888 / 0.927 |
| rule | history dependence | 0.992 (823) | 0.994 / 0.996 / 0.998 | 0.988 / 0.993 / 0.995 |
| rule | none of these | n/a (823) | 1.000 / 1.000 / 1.000 | n/a / n/a / n/a |
| change | fixed standard | 0.751 (694) | 0.945 / 0.942 / 0.928 | 0.772 / 0.772 / 0.710 |
| change | relative standard | 0.876 (694) | 0.965 / 0.978 / 0.970 | 0.851 / 0.910 / 0.867 |
| change | graded amount | 0.794 (694) | 0.944 / 0.958 / 0.945 | 0.764 / 0.840 / 0.775 |
| change | flat amount | 0.897 (694) | 0.991 / 0.999 / 0.993 | 0.846 / 0.975 / 0.868 |
| change | limit on amount | 0.824 (694) | 0.951 / 0.955 / 0.964 | 0.805 / 0.824 / 0.846 |
| change | round dependence | 0.851 (694) | 0.915 / 0.934 / 0.935 | 0.824 / 0.865 / 0.864 |
| change | switching dependence | 0.833 (694) | 0.945 / 0.939 / 0.954 | 0.824 / 0.812 / 0.861 |
| change | history dependence | 0.945 (694) | 0.976 / 0.981 / 0.974 | 0.941 / 0.956 / 0.938 |
| change | none of these | 0.617 (694) | 0.932 / 0.957 / 0.955 | 0.503 / 0.621 / 0.716 |

Pairs in the order: deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3, deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview, zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview.

## Rule items

### fixed standard

Fleiss' kappa 0.738 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.961 | 0.699 | no | no: 41, no | yes: 26, yes | no: 6, yes | yes: 750 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.962 | 0.724 | no | no: 45, no | yes: 22, yes | no: 9, yes | yes: 747 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.977 | 0.800 | no | no: 41, no | yes: 6, yes | no: 13, yes | yes: 763 |

### relative standard

Fleiss' kappa 0.923 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.970 | 0.917 | no | no: 612, no | yes: 22, yes | no: 3, yes | yes: 186 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.973 | 0.927 | no | no: 613, no | yes: 21, yes | no: 1, yes | yes: 188 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.972 | 0.926 | no | no: 603, no | yes: 12, yes | no: 11, yes | yes: 197 |

### graded amount

Fleiss' kappa 0.993 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 1.000 | 1.000 | no | no: 49, yes | yes: 774 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.999 | 0.989 | no | no: 49, yes | no: 1, yes | yes: 773 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.999 | 0.989 | no | no: 49, yes | no: 1, yes | yes: 773 |

### flat amount

Fleiss' kappa 0.910 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.985 | 0.891 | no | no: 758, no | yes: 1, yes | no: 11, yes | yes: 53 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.991 | 0.939 | no | no: 757, no | yes: 2, yes | no: 5, yes | yes: 59 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.987 | 0.897 | no | no: 760, no | yes: 9, yes | no: 2, yes | yes: 52 |

### limit on amount

Fleiss' kappa 0.901 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.942 | 0.880 | no | no: 453, no | yes: 9, yes | no: 39, yes | yes: 322 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.942 | 0.880 | no | no: 458, no | yes: 4, yes | no: 44, yes | yes: 317 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.973 | 0.944 | no | no: 486, no | yes: 6, yes | no: 16, yes | yes: 315 |

### round dependence

Fleiss' kappa 0.909 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.981 | 0.901 | no | no: 83, no | yes: 7, yes | no: 9, yes | yes: 724 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.979 | 0.894 | no | no: 82, no | yes: 8, yes | no: 9, yes | yes: 724 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.987 | 0.932 | no | no: 86, no | yes: 6, yes | no: 5, yes | yes: 726 |

### switching dependence

Fleiss' kappa 0.902 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.951 | 0.892 | no | no: 523, no | yes: 35, yes | no: 5, yes | yes: 260 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.949 | 0.888 | no | no: 517, no | yes: 41, yes | no: 1, yes | yes: 264 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.966 | 0.927 | no | no: 509, no | yes: 19, yes | no: 9, yes | yes: 286 |

### history dependence

Fleiss' kappa 0.992 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.994 | 0.988 | no | no: 459, no | yes: 3, yes | no: 2, yes | yes: 359 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.996 | 0.993 | no | no: 459, no | yes: 3, yes | yes: 361 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.998 | 0.995 | no | no: 459, no | yes: 2, yes | yes: 362 |

### none of these

Fleiss' kappa n/a (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 1.000 | n/a | no | no: 823 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 1.000 | n/a | no | no: 823 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 1.000 | n/a | no | no: 823 |

## Change items

### fixed standard

Fleiss' kappa 0.751 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.945 | 0.772 | no | no: 578, no | yes: 17, yes | no: 21, yes | yes: 78 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.942 | 0.772 | no | no: 571, no | yes: 24, yes | no: 16, yes | yes: 83 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.928 | 0.710 | no | no: 568, no | yes: 31, yes | no: 19, yes | yes: 76 |

### relative standard

Fleiss' kappa 0.876 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.965 | 0.851 | no | no: 589, no | yes: 6, yes | no: 18, yes | yes: 81 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.978 | 0.910 | no | no: 590, no | yes: 5, yes | no: 10, yes | yes: 89 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.970 | 0.867 | no | no: 593, no | yes: 14, yes | no: 7, yes | yes: 80 |

### graded amount

Fleiss' kappa 0.794 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.944 | 0.764 | no | no: 579, no | yes: 10, yes | no: 29, yes | yes: 76 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.958 | 0.840 | no | no: 572, no | yes: 17, yes | no: 12, yes | yes: 93 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.945 | 0.775 | no | no: 577, no | yes: 31, yes | no: 7, yes | yes: 79 |

### flat amount

Fleiss' kappa 0.897 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.991 | 0.846 | no | no: 671, no | yes: 2, yes | no: 4, yes | yes: 17 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.999 | 0.975 | no | no: 673, yes | no: 1, yes | yes: 20 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.993 | 0.868 | no | no: 672, no | yes: 3, yes | no: 2, yes | yes: 17 |

### limit on amount

Fleiss' kappa 0.824 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.951 | 0.805 | no | no: 575, no | yes: 7, yes | no: 27, yes | yes: 85 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.955 | 0.824 | no | no: 575, no | yes: 7, yes | no: 24, yes | yes: 88 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.964 | 0.846 | no | no: 588, no | yes: 14, yes | no: 11, yes | yes: 81 |

### round dependence

Fleiss' kappa 0.851 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.915 | 0.824 | no | no: 384, no | yes: 4, yes | no: 55, yes | yes: 251 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.934 | 0.865 | no | no: 375, no | yes: 13, yes | no: 33, yes | yes: 273 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.935 | 0.864 | no | no: 401, no | yes: 38, yes | no: 7, yes | yes: 248 |

### switching dependence

Fleiss' kappa 0.833 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.945 | 0.824 | no | no: 541, no | yes: 25, yes | no: 13, yes | yes: 115 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.939 | 0.812 | no | no: 533, no | yes: 33, yes | no: 9, yes | yes: 119 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.954 | 0.861 | no | no: 532, no | yes: 22, yes | no: 10, yes | yes: 130 |

### history dependence

Fleiss' kappa 0.945 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.976 | 0.941 | no | no: 482, no | yes: 1, yes | no: 16, yes | yes: 195 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.981 | 0.956 | no | no: 475, no | yes: 8, yes | no: 5, yes | yes: 206 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.974 | 0.938 | no | no: 480, no | yes: 18, yes | yes: 196 |

### none of these

Fleiss' kappa 0.617 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.932 | 0.503 | no | no: 620, no | yes: 41, yes | no: 6, yes | yes: 27 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.957 | 0.621 | no | no: 637, no | yes: 24, yes | no: 6, yes | yes: 27 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.955 | 0.716 | no | no: 619, no | yes: 7, yes | no: 24, yes | yes: 44 |
