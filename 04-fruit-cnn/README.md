# Fruit image classification

Train a three-block CNN on five fruit classes. The model rescales RGB values internally. A single softmax produces class scores. Compare training and validation accuracy before evaluating the separate test set.

[Open notebook](project.ipynb) · [Setup](../README.md)

## Local inputs

Place these files in this project’s `data/` folder.

- `image classification data.zip`
- `Apple (1).jpeg`

Use a trusted ZIP with train, valid and test at its root, each with identical fruit class folders. The JPEG is only used for the final example.

Original five-epoch run on 549 training and 200 validation images finished at 44.08% training and 26% validation accuracy. Validation peaked at 29% in epoch four. These scores are from the original notebook, before edits.

## Results

![Original accuracy curves](accuracy.png)
