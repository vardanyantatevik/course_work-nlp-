# Քայլ 3. Word2Vec հատկանիշներ + Logistic Regression
import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
import common

train, test = common.load_data()
train_tokens = [t.split() for t in train["text_clean"]]
test_tokens = [t.split() for t in test["text_clean"]]

# Word2Vec-ն ուսուցանվում է ՄԻԱՅՆ train տեքստերի վրա
w2v = Word2Vec(sentences=train_tokens, vector_size=100, window=5, min_count=1, sg=1, epochs=30, seed=42, workers=1)
print("Բառարանի չափ:", len(w2v.wv))


def sentence_vector(tokens):
    # Նախադասության վեկտոր = բառերի վեկտորների միջինը
    vecs = [w2v.wv[w] for w in tokens if w in w2v.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(w2v.vector_size)

X_train = np.array([sentence_vector(t) for t in train_tokens])
X_test = np.array([sentence_vector(t) for t in test_tokens])

model = LogisticRegression(C=20, max_iter=2000)
model.fit(X_train, train["category"])
pred = model.predict(X_test)
common.evaluate("Word2Vec + LogReg", test["category"], pred)
