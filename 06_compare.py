# Քայլ 6. Մոդելների համեմատություն՝ Accuracy, Precision, Recall, F1-score
import json
import pandas as pd
import matplotlib.pyplot as plt
import common

with open(common.RESULTS_DIR / "results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

df = pd.DataFrame.from_dict(results, orient="index")
df.index.name = "Model"
df = df[["accuracy", "precision", "recall", "f1_score"]]
df = df.sort_values("f1_score", ascending=False)

print("\nՄոդելների համեմատական աղյուսակ (macro average):")
print(df.round(4).to_string())

df.to_csv(common.RESULTS_DIR / "comparison.csv", encoding="utf-8-sig")
df.round(4).to_excel(common.RESULTS_DIR / "comparison.xlsx")


ax = df.plot(kind="bar", figsize=(11, 6), rot=15)
ax.set_title("Model comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.0)
ax.legend(["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"])
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(common.RESULTS_DIR / "comparison_metrics.png", dpi=180)
plt.close()

print("\nՊահպանվեցին՝")
print(" - results/comparison.csv")
print(" - results/comparison.xlsx")
print(" - results/comparison_metrics.png")
print(" - յուրաքանչյուր մոդելի confusion_matrix_*.csv և confusion_matrix_*.png")
