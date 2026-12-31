# Rater agreement

Rulebook sha256 0c62c004b4ec.

Consistency of rated changes: 630 of 694 (0.908); 387 with no difference in the majority rule features.

## Overall

| items | pooled Fleiss' kappa (n) | mean of the features' Fleiss' kappas | same feature set, all raters (n) |
|---|---|---|---|
| rule | 0.954 (7407) | 0.900 | 0.740 (823) |
| change | 0.837 (6246) | 0.808 | 0.579 (694) |

| items | raters | agreement (pooled) | Cohen's kappa (pooled) | same feature set |
|---|---|---|---|---|
| rule | deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 0.974 | 0.949 | 0.795 |
| rule | deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.974 | 0.948 | 0.800 |
| rule | zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.982 | 0.964 | 0.857 |
| change | deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 0.945 | 0.805 | 0.663 |
| change | deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.959 | 0.861 | 0.720 |
| change | zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 0.955 | 0.843 | 0.705 |

## Per feature

| items | feature | Fleiss' kappa (n) | pairwise agreement | Cohen's kappa |
|---|---|---|---|---|
| rule | fixed standard | 0.740 (823) | 0.961 / 0.957 / 0.984 | 0.695 / 0.693 / 0.855 |
| rule | relative standard | 0.918 (823) | 0.964 / 0.972 / 0.972 | 0.902 / 0.924 / 0.927 |
| rule | graded amount | 0.993 (823) | 1.000 / 0.999 / 0.999 | 1.000 / 0.989 / 0.989 |
| rule | flat amount | 0.893 (823) | 0.982 / 0.988 / 0.987 | 0.864 / 0.915 / 0.897 |
| rule | limit on amount | 0.894 (823) | 0.939 / 0.944 / 0.964 | 0.875 / 0.885 / 0.924 |
| rule | round dependence | 0.885 (823) | 0.983 / 0.970 / 0.979 | 0.917 / 0.843 / 0.895 |
| rule | switching dependence | 0.888 (823) | 0.948 / 0.943 / 0.956 | 0.883 / 0.875 / 0.906 |
| rule | history dependence | 0.992 (823) | 0.994 / 0.995 / 0.999 | 0.988 / 0.990 / 0.998 |
| rule | none of these | n/a (823) | 1.000 / 1.000 / 1.000 | n/a / n/a / n/a |
| change | fixed standard | 0.729 (694) | 0.942 / 0.929 / 0.927 | 0.747 / 0.729 / 0.714 |
| change | relative standard | 0.865 (694) | 0.958 / 0.978 / 0.968 | 0.822 / 0.909 / 0.862 |
| change | graded amount | 0.769 (694) | 0.935 / 0.954 / 0.944 | 0.716 / 0.826 / 0.758 |
| change | flat amount | 0.862 (694) | 0.991 / 0.997 / 0.991 | 0.808 / 0.946 / 0.819 |
| change | limit on amount | 0.826 (694) | 0.941 / 0.963 / 0.967 | 0.762 / 0.856 / 0.859 |
| change | round dependence | 0.840 (694) | 0.905 / 0.932 / 0.932 | 0.802 / 0.861 / 0.858 |
| change | switching dependence | 0.832 (694) | 0.950 / 0.941 / 0.948 | 0.835 / 0.820 / 0.842 |
| change | history dependence | 0.929 (694) | 0.960 / 0.978 / 0.973 | 0.903 / 0.949 / 0.934 |
| change | none of these | 0.617 (694) | 0.922 / 0.955 / 0.944 | 0.534 / 0.643 / 0.682 |

Pairs in the order: deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3, deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview, zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview.

## Rule items

### fixed standard

Fleiss' kappa 0.740 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.961 | 0.695 | no | no: 40, no | yes: 30, yes | no: 2, yes | yes: 751 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.957 | 0.693 | no | no: 44, no | yes: 26, yes | no: 9, yes | yes: 744 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.984 | 0.855 | no | no: 41, no | yes: 1, yes | no: 12, yes | yes: 769 |

### relative standard

Fleiss' kappa 0.918 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.964 | 0.902 | no | no: 604, no | yes: 25, yes | no: 5, yes | yes: 189 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.972 | 0.924 | no | no: 611, no | yes: 18, yes | no: 5, yes | yes: 189 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.972 | 0.927 | no | no: 601, no | yes: 8, yes | no: 15, yes | yes: 199 |

### graded amount

Fleiss' kappa 0.993 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 1.000 | 1.000 | no | no: 49, yes | yes: 774 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.999 | 0.989 | no | no: 49, yes | no: 1, yes | yes: 773 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.999 | 0.989 | no | no: 49, yes | no: 1, yes | yes: 773 |

### flat amount

Fleiss' kappa 0.893 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.982 | 0.864 | no | no: 756, no | yes: 1, yes | no: 14, yes | yes: 52 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.988 | 0.915 | no | no: 754, no | yes: 3, yes | no: 7, yes | yes: 59 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.987 | 0.897 | no | no: 760, no | yes: 10, yes | no: 1, yes | yes: 52 |

### limit on amount

Fleiss' kappa 0.894 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.939 | 0.875 | no | no: 454, no | yes: 16, yes | no: 34, yes | yes: 319 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.944 | 0.885 | no | no: 462, no | yes: 8, yes | no: 38, yes | yes: 315 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.964 | 0.924 | no | no: 479, no | yes: 9, yes | no: 21, yes | yes: 314 |

### round dependence

Fleiss' kappa 0.885 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.983 | 0.917 | no | no: 88, no | yes: 6, yes | no: 8, yes | yes: 721 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.970 | 0.843 | no | no: 77, no | yes: 17, yes | no: 8, yes | yes: 721 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.979 | 0.895 | no | no: 82, no | yes: 14, yes | no: 3, yes | yes: 724 |

### switching dependence

Fleiss' kappa 0.888 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.948 | 0.883 | no | no: 523, no | yes: 33, yes | no: 10, yes | yes: 257 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.943 | 0.875 | no | no: 511, no | yes: 45, yes | no: 2, yes | yes: 265 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.956 | 0.906 | no | no: 505, no | yes: 28, yes | no: 8, yes | yes: 282 |

### history dependence

Fleiss' kappa 0.992 (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 0.994 | 0.988 | no | no: 459, no | yes: 4, yes | no: 1, yes | yes: 359 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.995 | 0.990 | no | no: 459, no | yes: 4, yes | yes: 360 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 0.999 | 0.998 | no | no: 459, no | yes: 1, yes | yes: 363 |

### none of these

Fleiss' kappa n/a (n 823)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 823 | 1.000 | n/a | no | no: 823 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 1.000 | n/a | no | no: 823 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 823 | 1.000 | n/a | no | no: 823 |

## Change items

### fixed standard

Fleiss' kappa 0.729 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.942 | 0.747 | no | no: 583, no | yes: 18, yes | no: 22, yes | yes: 71 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.929 | 0.729 | no | no: 563, no | yes: 38, yes | no: 11, yes | yes: 82 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.927 | 0.714 | no | no: 564, no | yes: 41, yes | no: 10, yes | yes: 79 |

### relative standard

Fleiss' kappa 0.865 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.958 | 0.822 | no | no: 585, no | yes: 11, yes | no: 18, yes | yes: 80 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.978 | 0.909 | no | no: 591, no | yes: 5, yes | no: 10, yes | yes: 88 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.968 | 0.862 | no | no: 591, no | yes: 12, yes | no: 10, yes | yes: 81 |

### graded amount

Fleiss' kappa 0.769 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.935 | 0.716 | no | no: 581, no | yes: 6, yes | no: 39, yes | yes: 68 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.954 | 0.826 | no | no: 569, no | yes: 18, yes | no: 14, yes | yes: 93 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.944 | 0.758 | no | no: 582, no | yes: 38, yes | no: 1, yes | yes: 73 |

### flat amount

Fleiss' kappa 0.862 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.991 | 0.808 | no | no: 675, no | yes: 1, yes | no: 5, yes | yes: 13 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.997 | 0.946 | no | no: 674, no | yes: 2, yes | yes: 18 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.991 | 0.819 | no | no: 674, no | yes: 6, yes | yes: 14 |

### limit on amount

Fleiss' kappa 0.826 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.941 | 0.762 | no | no: 573, no | yes: 8, yes | no: 33, yes | yes: 80 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.963 | 0.856 | no | no: 574, no | yes: 7, yes | no: 19, yes | yes: 94 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.967 | 0.859 | no | no: 588, no | yes: 18, yes | no: 5, yes | yes: 83 |

### round dependence

Fleiss' kappa 0.840 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.905 | 0.802 | no | no: 387, no | yes: 13, yes | no: 53, yes | yes: 241 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.932 | 0.861 | no | no: 378, no | yes: 22, yes | no: 25, yes | yes: 269 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.932 | 0.858 | no | no: 398, no | yes: 42, yes | no: 5, yes | yes: 249 |

### switching dependence

Fleiss' kappa 0.832 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.950 | 0.835 | no | no: 546, no | yes: 17, yes | no: 18, yes | yes: 113 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.941 | 0.820 | no | no: 530, no | yes: 33, yes | no: 8, yes | yes: 123 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.948 | 0.842 | no | no: 533, no | yes: 31, yes | no: 5, yes | yes: 125 |

### history dependence

Fleiss' kappa 0.929 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.960 | 0.903 | no | no: 475, no | yes: 4, yes | no: 24, yes | yes: 191 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.978 | 0.949 | no | no: 473, no | yes: 6, yes | no: 9, yes | yes: 206 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.973 | 0.934 | no | no: 481, no | yes: 18, yes | no: 1, yes | yes: 194 |

### none of these

Fleiss' kappa 0.617 (n 694)

| raters | n | agreement | Cohen's kappa | confusion |
|---|---|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / zai-org/GLM-5.3 | 694 | 0.922 | 0.534 | no | no: 604, no | yes: 48, yes | no: 6, yes | yes: 36 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.955 | 0.643 | no | no: 632, no | yes: 20, yes | no: 11, yes | yes: 31 |
| zai-org/GLM-5.3 / mistralai/NemoChonk-Flash-422B-A24B-Preview | 694 | 0.944 | 0.682 | no | no: 607, no | yes: 3, yes | no: 36, yes | yes: 48 |
