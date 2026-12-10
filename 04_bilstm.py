# Քայլ 4. BiLSTM (PyTorch)
import random
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import common

SEED = 42
MAX_LEN = 40
EMB_DIM = 100
HIDDEN = 128
BATCH = 64
EPOCHS = 40
PATIENCE = 6  # եթե validation-ը 6 epoch չի լավանում՝ կանգնեցնել

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Սարք:", device)

train, test = common.load_data()
le = LabelEncoder()
y_all = le.fit_transform(train["category"])
y_test = le.transform(test["category"])

# validation (10%) ուսուցման ընթացքում լավագույն epoch-ն ընտրելու համար
tr_txt, va_txt, y_tr, y_va = train_test_split(
    train["text_clean"].tolist(), y_all, test_size=0.1, stratify=y_all, random_state=SEED)

# Բառարան (միայն train-ից). 0 = padding, 1 = անհայտ բառ
counter = Counter(w for t in tr_txt for w in t.split())
vocab = {w: i + 2 for i, (w, _) in enumerate(counter.most_common())}

def encode(texts):
    ids = torch.zeros(len(texts), MAX_LEN, dtype=torch.long)
    lengths = torch.zeros(len(texts), dtype=torch.long)
    for i, t in enumerate(texts):
        seq = [vocab.get(w, 1) for w in t.split()][:MAX_LEN] or [1]
        ids[i, :len(seq)] = torch.tensor(seq)
        lengths[i] = len(seq)
    return ids, lengths


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMB_DIM, HIDDEN, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(HIDDEN * 2, n_classes)

    def forward(self, x, lengths):
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        h = torch.cat([h[-2], h[-1]], dim=1)  # առաջ + հետ ուղղությունների վերջին վիճակներ
        return self.fc(self.drop(h))

X_tr, L_tr = encode(tr_txt)
X_va, L_va = encode(va_txt)
X_te, L_te = encode(test["text_clean"].tolist())
y_tr_t, y_va_t = torch.tensor(y_tr), torch.tensor(y_va)

model = BiLSTM(len(vocab) + 2, len(le.classes_)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

def predict(X, L):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out = model(X[i:i + 256].to(device), L[i:i + 256])
            preds.append(out.argmax(1).cpu())
    return torch.cat(preds).numpy()

best_acc, best_state, wait = 0.0, None, 0
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(X_tr))
    total = 0.0
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        optimizer.zero_grad()
        out = model(X_tr[idx].to(device), L_tr[idx])
        loss = loss_fn(out, y_tr_t[idx].to(device))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    val_acc = (predict(X_va, L_va) == y_va).mean()
    print(f"Epoch {epoch:2d} | loss {total / len(perm):.4f} | val acc {val_acc:.4f}")
    if val_acc > best_acc:
        best_acc, wait = val_acc, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
        if wait >= PATIENCE:
            print("Early stopping")
            break

model.load_state_dict(best_state)
pred = predict(X_te, L_te)
common.evaluate("BiLSTM", y_test, pred)
