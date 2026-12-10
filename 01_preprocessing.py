# Քայլ 1. Տվյալների բեռնում, ուսումնասիրություն և NLTK-ով նախնական մշակում
import re
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import common

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
train = pd.read_csv(URL + "train.csv")
test = pd.read_csv(URL + "test.csv")

# 1. Ուսումնասիրություն
print("Train:", train.shape, "| Test:", test.shape)
print("Բացակայող արժեքներ:", train.isnull().sum().sum())
print("Դասերի թիվը:", train["category"].nunique())
counts = train["category"].value_counts()
print("Դասի օրինակների քանակ՝ min =", counts.min(), ", max =", counts.max())
train["n_words"] = train["text"].str.split().str.len()
print("Բառերի միջին թիվ նախադասության մեջ:", round(train["n_words"].mean(), 1), "| max:", train["n_words"].max())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
counts.plot(kind="bar", ax=axes[0], legend=False)
axes[0].set_title("Class distribution (train)")
axes[0].set_xticks([])
axes[1].hist(train["n_words"], bins=30)
axes[1].set_title("Words per message")
plt.tight_layout()
plt.savefig(common.RESULTS_DIR / "data_exploration.png", dpi=150)
plt.close()

nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
lemmatizer = WordNetLemmatizer()


def clean(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text, preserve_line=True)  # NLTK tokenization
    # Stop-words չեն հեռացվում. օրինակ՝ not-ը կարող է փոխել intent-ի իմաստը։
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return " ".join(tokens)

train["text_clean"] = train["text"].apply(clean)
test["text_clean"] = test["text"].apply(clean)

print("\nՕրինակ:")
print("  Մինչև:", train["text"].iloc[0])
print("  Հետո :", train["text_clean"].iloc[0])

train[["text", "text_clean", "category"]].to_csv(common.DATA_DIR / "train_clean.csv", index=False)
test[["text", "text_clean", "category"]].to_csv(common.DATA_DIR / "test_clean.csv", index=False)
print("\nՊահպանվեց՝ data/train_clean.csv, data/test_clean.csv")
