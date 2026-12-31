# Lung cancer survey classification

Compare two random forests on the same stratified split. Inspect the confusion matrix for false positives and missed cases. These are survey labels. This exercise is unsuitable for clinical decisions.

[Open notebook](project.ipynb) · [Setup](../README.md)

## Local inputs

Place these files in this project’s `data/` folder.

- `Lungs_data.csv`

Use the original numeric survey features with AGE, GENDER (M/F) and LUNG_CANCER (YES/NO). Keep sensitive rows private.

## Results

The baseline reached 99.96% training accuracy and 53.67% test accuracy on 600 held-out rows. The constrained model scored 53.33%. Neither result supports clinical use.
