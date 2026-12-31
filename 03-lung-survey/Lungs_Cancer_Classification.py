# %%
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,precision_score,f1_score,recall_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

# %%
df = pd.read_csv("Lungs_data.csv")
df.head()


# %%
df["GENDER"] = df["GENDER"].map({
    "M":1,
    "F":0})

# %%
df["LUNG_CANCER"] = df["LUNG_CANCER"].map({
    "YES":1,
    "NO":0})

# %%
df

# %%
X = df.drop("LUNG_CANCER",axis = 1)
y = df["LUNG_CANCER"]

# %%
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state = 42)

# %%
numeric_features = ["AGE"]
preprocessor = ColumnTransformer(transformers = [
    ("num",StandardScaler(),numeric_features)], remainder="passthrough"
                                )

# %%
pipeline = Pipeline(steps = [
    ("preprocessor",StandardScaler()),
    ("model",RandomForestClassifier(class_weight = "balanced",n_estimators=200))
])

# %%
pipeline.fit(X_train,y_train)

# %%
y_pred = pipeline.predict(X_test)
y_pred

# %%
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# %%

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# %%
print("Training Accuracy:", pipeline.score(X_train, y_train))
print("Testing Accuracy:", pipeline.score(X_test, y_test))

# %%
from sklearn.ensemble import RandomForestClassifier

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42
    ))
])

# %%
pipeline.fit(X_train, y_train)

print("Training:", pipeline.score(X_train, y_train))
print("Testing:", pipeline.score(X_test, y_test))

# %%
print(df.corr()["LUNG_CANCER"].sort_values(ascending=False))

# %%

