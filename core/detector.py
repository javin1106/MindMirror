import os

import torch
from transformers import AutoModelForSequenceClassification, DistilBertTokenizerFast

LOCAL_MODEL = "artifacts/emotion_model"
MAX_LEN = 128


class EmotionDetector:
    """Fine-tuned DistilBERT (see notebooks/finetune.ipynb): 6 emotions + neutral."""

    def __init__(self, model_path: str | None = None):
        # the model is too big for GitHub: use the local folder when it exists,
        # otherwise the Hugging Face repo named in EMOTION_MODEL
        source = model_path or (LOCAL_MODEL if os.path.isdir(LOCAL_MODEL) else os.getenv("EMOTION_MODEL"))
        if not source:
            raise FileNotFoundError(
                f"No emotion model: run notebooks/finetune.ipynb to create {LOCAL_MODEL}, "
                "or set EMOTION_MODEL to a Hugging Face repo id"
            )
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source).eval()

    def predict(self, text: str) -> dict:
        """Return the strongest label (may be "neutral") and its probability."""
        if not text or not text.strip():
            return {"label": "neutral", "confidence": 0.0}

        inputs = self.tokenizer(text, truncation=True, max_length=MAX_LEN,
                                return_tensors="pt", return_token_type_ids=False)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(**inputs).logits)[0]

        best = int(probs.argmax())
        return {"label": self.model.config.id2label[best], "confidence": float(probs[best])}
