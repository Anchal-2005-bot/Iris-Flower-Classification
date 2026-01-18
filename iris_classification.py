# Iris Flower Classification
# Author: Anchal Kumari
# Description: Classifies iris flowers into Setosa, Versicolor, Virginica

# ==============================
# 1. Import Libraries
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==============================
# 2. Load Dataset
# ==============================
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species"] = df["species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

# ==============================
# 3. Exploratory Data Analysis
# ==============================
print("Dataset Preview:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# Create images folder if not exists
import os
os.makedirs("images", exist_ok=True)

# Pairplot
sns.pairplot(df, hue="species")
plt.savefig("images/pairplot.png")
plt.close()

# ==============================
# 4. Prepare Features & Target
# ==============================
X = df.drop("species", axis=1)
y = df["species"]

# ==============================
# 5. Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 6. Train Model
# ==============================
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# ==============================
# 7. Predictions
# ==============================
y_pred = model.predict(X_test)

# ==============================
# 8. Evaluation
# ==============================
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png")
plt.close()

print("\nOutput images saved in 'images/' folder.")
