# Քայլ 5. DistilBERT fine-tuning (Hugging Face)
# օգտագործվում է ՍՏԱՑՎԱԾ (չմաքրված) տեքստը՝ "text" սյունը
import random
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup)
import common

SEED = 42
MODEL_NAME = "distilbert-base-uncased"
EPOCHS = 5
BATCH = 32
LR = 5e-5
MAX_LEN = 64

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("Սարք:", device, "(CPU-ի վրա ուսուցումը կարող է տևել 1-2 ժամ)")

train, test = common.load_data()
le = LabelEncoder()
y_train = le.fit_transform(train["category"])
y_test = le.transform(test["category"])

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(le.classes_)).to(device)

def tokenize(texts):
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN)
    return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]} for i in range(len(texts))]

train_feats = tokenize(train["text"].tolist())
test_feats = tokenize(test["text"].tolist())


def make_batch(feats, idx):
    batch = tokenizer.pad([feats[i] for i in idx], return_tensors="pt")  # դինամիկ padding
    return {k: v.to(device) for k, v in batch.items()}

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * ((len(train_feats) + BATCH - 1) // BATCH)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = np.random.permutation(len(train_feats))
    total = 0.0
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        batch = make_batch(train_feats, idx)
        labels = torch.tensor(y_train[idx]).to(device)
        out = model(**batch, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total += out.loss.item() * len(idx)
    print(f"Epoch {epoch}/{EPOCHS} | loss {total / len(perm):.4f}")

# Գնահատում թեստային հավաքածուի վրա
model.eval()
preds = []
with torch.no_grad():
    for i in range(0, len(test_feats), 128):
        idx = list(range(i, min(i + 128, len(test_feats))))
        preds.append(model(**make_batch(test_feats, idx)).logits.argmax(1).cpu())
pred = torch.cat(preds).numpy()
common.evaluate("DistilBERT", y_test, pred)
