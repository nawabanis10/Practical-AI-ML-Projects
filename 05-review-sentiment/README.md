# Movie review sentiment

Fit TF-IDF and logistic regression on the training split and evaluate on held-out IMDb reviews. Try ten hand-written examples, then explore spaCy entities and a pretrained sentiment pipeline.

[Open notebook](project.ipynb) · [Setup](../README.md)

## Local inputs

Place these files in this project’s `data/` folder.

- `IMDB Dataset.csv`

Use columns review and sentiment. Run `python -m spacy download en_core_web_sm` first. The last cell downloads DistilBERT on first use.

## Results

The TF-IDF baseline achieved approximately 88% accuracy on 10,000 held-out reviews. The transformer example is a separate demonstration.
