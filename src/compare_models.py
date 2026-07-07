import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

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

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC()
}

model_names = []
accuracies = []

best_accuracy = 0
best_model = None
best_model_name = ""

print("=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    model_names.append(name)
    accuracies.append(accuracy * 100)

    print(f"{name:<25} {accuracy*100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

plt.figure(figsize=(8,5))

bars = plt.bar(
    model_names,
    accuracies
)

plt.title("Model Comparison")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy (%)")
plt.ylim(80,101)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.3,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig("outputs/model_comparison.png")

plt.close()

print("\nBest Model :", best_model_name)
print("Accuracy :", round(best_accuracy*100,2), "%")

print("\nModel saved successfully.")
print("Comparison graph saved successfully.")