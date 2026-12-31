# Supplementary Table: rater agreement

**Supplementary Table | Agreement of the three raters.** DeepSeek-V4.1, GLM-5.3 and Mistral-5-flash each named, on their own, the features of every version of the extended GLM-5.3 run: of its rule (parameters and code) and of its change against the version it was built on (a diff). The raters saw code only, with the chain's name masked; GLM-5.3 thus also rated rules it wrote. Fleiss' kappa of the three raters' yes or no per feature; agreement: the mean over the three pairs of the share of items on which a pair agrees. Last row: Fleiss' kappa pooled over all features, and the share of items on which all three name the same set of features.

| Feature | Rules: Fleiss' kappa | Rules: agreement | Changes: Fleiss' kappa | Changes: agreement |
|---|---|---|---|---|
| Fixed standard | 0.74 | 0.97 | 0.73 | 0.93 |
| Relative standard | 0.92 | 0.97 | 0.86 | 0.97 |
| Graded amount | 0.99 | 1.00 | 0.77 | 0.94 |
| Flat amount | 0.89 | 0.99 | 0.86 | 0.99 |
| Limit on amount | 0.89 | 0.95 | 0.83 | 0.96 |
| Round dependence | 0.89 | 0.98 | 0.84 | 0.92 |
| Switching dependence | 0.89 | 0.95 | 0.83 | 0.95 |
| History dependence | 0.99 | 1.00 | 0.93 | 0.97 |
| All features, pooled | 0.95 | 0.74 | 0.84 | 0.58 |

## Results

- Over all features, Fleiss' kappa is 0.95 for rules and 0.84 for changes; all three raters name the same set of features for 74% of rules and 58% of changes. Of 694 rated changes, 91% name every feature in which the majority labels of the rule before and after the change differ. (Supplementary Table)
