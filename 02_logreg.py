# Քայլ 2. Logistic Regression + TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import common

train, test = common.load_data()

# Հատկանիշներ. TF-IDF (բառեր + երկբառ հաջորդականություններ)
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X_train = vectorizer.fit_transform(train["text_clean"])  # fit ՄԻԱՅՆ train-ի վրա
X_test = vectorizer.transform(test["text_clean"])
print("TF-IDF չափս:", X_train.shape)

# Մոդել
model = LogisticRegression(C=20, max_iter=1000)
model.fit(X_train, train["category"])

# Գնահատում
pred = model.predict(X_test)
common.evaluate("LogReg + TF-IDF", test["category"], pred)

with open(common.RESULTS_DIR / "logreg_report.txt", "w", encoding="utf-8") as f:
    f.write(classification_report(test["category"], pred, zero_division=0))
print("Մանրամասն հաշվետվություն՝ results/logreg_report.txt")
