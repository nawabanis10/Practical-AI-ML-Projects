# %%
import pandas as pd

# %%
df = pd.read_csv("customer_segmentation_dataset_5000.csv")
df.head()

# %%
df = df.drop(["CustomerID",	"Gender"], axis = 1)
df

# %%
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
preprocessor = ColumnTransformer(transformers =[
    ("num",StandardScaler(), ["Age",	"AnnualIncome",	"SpendingScore"])
])

# %%
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans

pipeline = Pipeline([
    ("preprocessor",preprocessor),
    ("model",KMeans(n_clusters = 3))
])

pipeline.fit(df)

 

# %%
clusters = pipeline.predict(df)
clusters

# %%
df["Clusters"] = clusters
df

# %%
df.groupby("Clusters")[["Age","AnnualIncome", "SpendingScore"]].mean()

# %%
import matplotlib.pyplot as plt

plt.figure(figsize = (10,6))
plt.scatter(df["AnnualIncome"],
            df["SpendingScore"],
            c = df["Clusters"],
            alpha = 0.6)

plt.xlabel("AnnualIncome")
plt.ylabel("SpendingScore")
plt.title("Customer_Segmentation")

plt.show()
 

# %%
inertia = []

for k in range(1,11):
    model = KMeans(n_clusters = k, random_state = 42)
    model.fit(df)
    inertia.append(model.inertia_)


inertia

# %%
plt.plot(range(1,11),inertia,marker = "o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.show()

# %%
def get_customer_type(cluster):
    mapping = {
        0: "Low Spender",
        1: "Premium Shopper",
        2: "Budget Shopper"
    }
    return mapping.get(cluster, "Unknown")

# %%
df['CustomerType'] = df['Clusters'].apply(get_customer_type)

# %%
new_customer = pd.DataFrame({
    'Age': [40],
    'AnnualIncome': [85000],
    'SpendingScore': [80]
})

prediction = pipeline.predict(new_customer)

print("Customer Type:", get_customer_type(prediction[0]))

# %%

