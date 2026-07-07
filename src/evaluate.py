import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("dataset/iris_clean.csv")

encoder = LabelEncoder()

df["species"] = encoder.fit_transform(df["species"])

X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/best_model.pkl")

X_test = scaler.transform(X_test)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(f"Accuracy : {accuracy*100:.2f}%")

print("\nClassification Report\n")
print(classification_report(
    y_test,
    prediction,
    target_names=encoder.classes_
))

cm = confusion_matrix(y_test, prediction)

print("Confusion Matrix\n")
print(cm)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")

plt.close()

print("\nConfusion matrix image saved successfully!")