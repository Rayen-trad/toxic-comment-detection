import os
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = os.getenv("MODEL_NAME", "unitary/toxic-bert")
THRESHOLD = 0.5
MAX_LENGTH = 256

_URL = re.compile(r"https?://\S+|www\.\S+")
_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_REPEAT = re.compile(r"(.)\1{3,}")
_SPACE = re.compile(r"\s+")


def preprocess(text: str) -> str:
    text = _URL.sub(" ", text)
    text = _IP.sub(" ", text)
    text = _REPEAT.sub(r"\1\1\1", text)
    return _SPACE.sub(" ", text).strip()


class ToxicityModel:
    def __init__(self, name: str = MODEL_NAME):
        self.name = name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.inference_mode()
    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        batch = self.tokenizer(
            [preprocess(t) for t in texts],
            padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
        ).to(self.device)
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            logits = self.model(**batch).logits
        probs = torch.sigmoid(logits.float()).cpu().tolist()
        return [dict(zip(self.labels, row)) for row in probs]


if __name__ == "__main__":
    assert preprocess("see http://x.com  from 10.0.0.1\n\nsoooooo bad") == "see from sooo bad"
    m = ToxicityModel()
    clean, toxic = m.predict(["Thanks for fixing the article, great work!", "You are a stupid idiot, shut up"])
    print(clean, toxic, sep="\n")
    assert max(clean.values()) < THRESHOLD and toxic["toxic"] > THRESHOLD and toxic["insult"] > THRESHOLD
    print("OK")
