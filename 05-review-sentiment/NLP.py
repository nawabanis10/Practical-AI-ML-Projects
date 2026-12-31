# %%
import torch
import transformers
from transformers import pipeline

print(torch.__version__)
print(transformers.__version__)
import pandas as pd
import spacy

# %%
df = pd.read_csv("IMDB Dataset.csv")
df.head()

# %%
X = df["review"]
y = df["sentiment"]

# %%
import spacy

nlp = spacy.load("en_core_web_sm")

doc = nlp("Ali works at Google in London.")

for ent in doc.ents:
    print(ent.text, ent.label_)

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# %%
model = Pipeline([
    ("tfidf",TfidfVectorizer(
        stop_words = "english",
        max_features = 2000,
        lowercase=True)),
    ("clf",LogisticRegression(max_iter=1000))

])

model.fit(X,y)

# %%
tests = [
    "The film was breathtaking, every scene felt alive and full of emotion.",
    "What a disaster. The story made no sense and the acting was laughable.",
    "A beautiful soundtrack combined with strong performances—truly unforgettable.",
    "I can't believe I wasted money on this. Easily the worst film of the year.",
    "An absolute joy to watch! Heartwarming and funny at the same time.",
    "Dull, predictable, and painfully slow. I almost fell asleep.",
    "The characters felt real, and the plot kept me hooked till the end.",
    "Poorly written and badly directed. Nothing could save this mess.",
    "A cinematic gem that I'd recommend to anyone who loves good storytelling.",
    "Awful editing and terrible pacing. It dragged on forever."
]

# %%
for t in tests:
    print(t,"->", model.predict([t]))

# %%
from transformers import pipeline

# %%
from transformers import pipeline

classifier = pipeline("sentiment-analysis")

classifier("This movie was absolutely amazing!")
