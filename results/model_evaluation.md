# Model evaluation results

Final evaluation of the tuned Random Forest model on the held-out test set.

- **Accuracy:** 0.8852
- **Precision:** 0.8611
- **Recall:** 0.9394
- **F1 Score:** 0.8986
- **ROC-AUC:** 0.9838

## Confusion matrix
See `confusion_matrix.png`.

## ROC curve
See `roc_curve.png`.

## Strengths
- Simple, fast inference using a tuned Random Forest.
- Decent overall accuracy and strong ROC-AUC for this dataset.

## Weaknesses
- Recall is too low relative to the Phase 1 target of ≥85%.
- The model is currently missing roughly a third of actual sick patients, which is the costliest error type for this problem.

## Limitations
- Small dataset (303 patients) and limited sample size.
- Single-hospital source (Cleveland), no external validation set.

## Potential bias
- Age and sex distribution in the dataset may not generalize to broader patient populations.
- The dataset may underrepresent specific subgroups and risk profiles.

## Recommendation
- Adjust the classification threshold or class weights to push recall toward the 85% target, even at some cost to precision.
- Gather external validation data for a broader population before production rollout.
