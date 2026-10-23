# Reproduced original thermal checkpoint baseline

- Validation protocol: existing stratified random validation split; seed 42; 20%; no retraining
- Samples: 646 train / 162 validation; validation classes {'LOW': 54, 'MEDIUM': 54, 'HIGH': 54}
- Model/device: facebook/dinov3-vits16-pretrain-lvd1689m / cpu
- Accuracy: 0.561728
- Balanced accuracy: 0.561728
- Macro F1: 0.554260
- Weighted F1: 0.554260
- Majority baseline: 0.333333

```text
              precision    recall  f1-score   support

         LOW     0.5000    0.5556    0.5263        54
      MEDIUM     0.5250    0.3889    0.4468        54
        HIGH     0.6452    0.7407    0.6897        54

    accuracy                         0.5617       162
   macro avg     0.5567    0.5617    0.5543       162
weighted avg     0.5567    0.5617    0.5543       162

```

These are agreement metrics against the generated temperature-percentile pseudo-labels. The random split contains exact-duplicate leakage; see the dataset audit.
