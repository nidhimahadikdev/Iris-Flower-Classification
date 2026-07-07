import pandas as pd
import joblib

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoder = joblib.load("models/label_encoder.pkl")

print("=" * 50)
print("IRIS FLOWER CLASSIFICATION")
print("=" * 50)

sepal_length = float(input("Enter Sepal Length (cm): "))
sepal_width = float(input("Enter Sepal Width (cm): "))
petal_length = float(input("Enter Petal Length (cm): "))
petal_width = float(input("Enter Petal Width (cm): "))

sample = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=[
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]
)

sample = scaler.transform(sample)

prediction = model.predict(sample)
probability = model.predict_proba(sample)

species = encoder.inverse_transform(prediction)

confidence = probability.max() * 100

print("\n" + "=" * 50)

print("Predicted Species :", species[0])

print("Prediction Confidence :", round(confidence,2), "%")

print("=" * 50)