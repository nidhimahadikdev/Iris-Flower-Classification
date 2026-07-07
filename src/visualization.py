import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/iris_clean.csv")

plt.figure(figsize=(6, 4))

sns.countplot(
    data=df,
    x="species",
    palette="Set2"
)

plt.title("Species Distribution")
plt.xlabel("Species")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig("outputs/species_distribution.png")

plt.close()

pair = sns.pairplot(
    df,
    hue="species",
    palette="Set2"
)

pair.savefig("outputs/pairplot.png")

plt.close()

plt.figure(figsize=(7, 5))

sns.heatmap(
    df.drop("species", axis=1).corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png")

plt.close()

df.drop("species", axis=1).hist(
    figsize=(10, 8),
    color="skyblue",
    edgecolor="black"
)

plt.suptitle("Feature Distributions", fontsize=16)

plt.tight_layout()

plt.savefig("outputs/feature_histograms.png")

plt.close()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

sns.countplot(
    data=df,
    x="species",
    palette="Set2",
    ax=axes[0, 0]
)

axes[0, 0].set_title("Species Distribution")

sns.scatterplot(
    data=df,
    x="sepal_length",
    y="petal_length",
    hue="species",
    palette="Set2",
    ax=axes[0, 1]
)

axes[0, 1].set_title("Sepal vs Petal Length")

sns.boxplot(
    data=df,
    x="species",
    y="petal_width",
    palette="Set2",
    ax=axes[1, 0]
)

axes[1, 0].set_title("Petal Width")

sns.heatmap(
    df.drop("species", axis=1).corr(),
    annot=True,
    cmap="coolwarm",
    ax=axes[1, 1]
)

axes[1, 1].set_title("Correlation")

plt.tight_layout()

plt.savefig("outputs/dashboard.png")

plt.close()

print("=" * 50)
print("Visualizations Created Successfully!")
print("=" * 50)

print("\nSaved Files:")
print("✓ species_distribution.png")
print("✓ pairplot.png")
print("✓ correlation_heatmap.png")
print("✓ feature_histograms.png")
print("✓ dashboard.png")

import os

files = [
    "species_distribution.png",
    "pairplot.png",
    "correlation_heatmap.png",
    "feature_histograms.png",
    "dashboard.png"
]

print("\nOpening Images...\n")

for file in files:

    path = os.path.abspath(os.path.join("outputs", file))

    if os.path.exists(path):
        os.startfile(path)
        print(f"Opened: {file}")
    else:
        print(f"Not Found: {file}")