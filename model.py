import os
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# Config 
MODEL_NAME = os.getenv("FN_MODEL_NAME", "distilbert-base-uncased")  
MAX_LEN = int(os.getenv("FN_MAX_LEN", "128"))
BATCH_SIZE = int(os.getenv("FN_BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("FN_EPOCHS", "2"))  
LR = float(os.getenv("FN_LR", "2e-5"))
MODEL_DIR = os.getenv("FN_MODEL_DIR", "trained_model")

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_tokenizer = None
_model = None

# Dataset 
class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item

#  Training
def train_model(
    csv_path="combined_politifact_labeled.csv",
    model_name=MODEL_NAME,
    out_dir=MODEL_DIR,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LR,
    max_len=MAX_LEN,
):
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(csv_path)
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    ds = FakeNewsDataset(texts, labels, tokenizer, max_len=max_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=torch.cuda.is_available(),
    )

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    num_training_steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, num_training_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available()) 

    model.train()
    for epoch in range(epochs):
        for batch in loader:
            batch = {k: v.to(_device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                out = model(**{k: batch[k] for k in ("input_ids", "attention_mask")}, labels=batch["labels"])
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir

#  Inference service
def load_service(model_dir=MODEL_DIR):
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(model_dir)
        _model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(_device).eval()
        for p in _model.parameters():
            p.requires_grad_(False)
    return predict 

@torch.inference_mode()
def predict(text, likes=0, retweets=0, credibility=0):
    """
    Keep this fast: no Wikipedia, no SHAP, no SentenceTransformer.
    If you later want explanations, compute them offline or on a separate endpoint.
    """
    if _tokenizer is None or _model is None:
        load_service()

    enc = _tokenizer(
        str(text),
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(_device)

    logits = _model(**enc).logits
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    label_idx = int(torch.argmax(probs).item())
    label = "Fake" if label_idx == 0 else "Real"
    confidence = float(probs[label_idx].item()) * 100.0

    meta_boost = min(max((credibility - 50) / 200.0, -0.1), 0.1)  
    confidence = max(0.0, min(100.0, confidence * (1.0 + meta_boost)))

    return {"label": label, "confidence": confidence}
    
if __name__ == "__main__":
    train_model()