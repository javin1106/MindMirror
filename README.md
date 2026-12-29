# MindMirror 🧠

An AI journaling companion that detects the emotion in what you write, looks up a matching coping technique, and replies with a short, supportive reflection. The app's colours change with your mood.

**Live app:** https://mindmirror.streamlit.app/

> MindMirror is a reflection tool, not a substitute for professional mental health care. If you are in crisis, contact your local emergency number or find a helpline at [findahelpline.com](https://findahelpline.com).

## How it works

```mermaid
flowchart TD
    A[Your message] --> B{Crisis check}
    B -- match --> C[Fixed reply with helplines<br/>no LLM involved]
    B -- no match --> D{Greeting or small talk?}
    D -- yes --> E[Casual reply]
    D -- no --> F[Emotion detector<br/>fine-tuned DistilBERT]
    F -- neutral or below 50% --> E
    F -- emotion found --> G[Find coping techniques<br/>MiniLM + FAISS]
    G --> H[Supportive reply<br/>gpt-oss-120b on Groq]
```

- **Crisis check:** every message is checked for signs of suicide or self-harm risk first. A match gets a fixed message with helplines, not one written by the LLM.
- **Emotion detection:** anger, fear, joy, love, sadness, surprise or neutral.
- **Guidance sources:** each supportive reply shows the techniques it was based on.
- **Mood theme and timeline:** the interface follows your current emotion, and the sidebar lists recent ones.

## The emotion model

The first version was a BiLSTM trained from scratch on the Kaggle emotions dataset. It scored 89% on that dataset's test set but did poorly on real journal-style sentences: "I am not happy at all today" came out as joy (85%). It also had no neutral class.

The current model is `distilbert-base-uncased`, fine-tuned on [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (43,410 training comments):

- 28 original labels grouped into 6 emotions + neutral
- multi-label training with a class-weighted loss, because fear is only 1.7% of the data
- all weights trained for 3 epochs, keeping the epoch with the best validation macro-F1

### Results

On 70 journal-style sentences ([journal_test.csv](journal_test.csv)):

| | BiLSTM | Fine-tuned DistilBERT |
|---|---|---|
| Strongest guess is correct | 30% | **57%** |
| Same, emotional sentences only | 25% | **50%** |

On the GoEmotions test set (7 grouped labels), DistilBERT scores **0.643 macro-F1** with 0.5 cut-offs.

The 70 sentences were written and labelled by an AI assistant before any predictions were seen. The set is small, so read the numbers as a guide. Details are in [notebooks/evaluate.ipynb](notebooks/evaluate.ipynb).

## Run locally

Tested with Python 3.12.

```bash
git clone https://github.com/javin1106/MindMirror.git
cd MindMirror
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Add your [Groq](https://console.groq.com) API key** in a `.env` file:

```bash
GROQ_API_KEY=your_key_here
```

**Get the emotion model.** At 257 MB it is too big for GitHub, so do one of these:

- **Download it (easiest):** add `EMOTION_MODEL=javin1106/mindmirror-emotion` to `.env`. The app downloads [the model](https://huggingface.co/javin1106/mindmirror-emotion) on first start.
- **Train it:** install PyTorch and the packages in [requirements-train.txt](requirements-train.txt), then run [notebooks/finetune.ipynb](notebooks/finetune.ipynb). This takes about 5 minutes on an RTX 4060 laptop GPU and saves to `artifacts/emotion_model/`.

**Start the app:**

```bash
streamlit run app.py
```

**Run the crisis check tests:**

```bash
python tests/test_safety.py
```

## Project structure

| Path | What it is |
|---|---|
| `app.py` | Streamlit interface and message flow |
| `core/safety.py` | Crisis check and helpline message |
| `core/detector.py` | Emotion detector |
| `core/retriever.py` | Coping technique search |
| `core/llm.py` | Prompts and Groq calls |
| `emotion_behaviour_data/` | Coping techniques, one file per emotion |
| `notebooks/finetune.ipynb` | DistilBERT training |
| `notebooks/evaluate.ipynb` | Comparison of the old and new models |
| `notebooks/train.ipynb` | Original BiLSTM training |
| `artifacts/` | BiLSTM files, kept for the comparison |

## Limitations

- **Implied feelings are often missed.** "Nobody remembered my birthday" is read as neutral.
- **The crisis check uses English keywords.** It misses indirect phrasing and other languages.
- **Messages are sent to Groq** to generate replies, along with the last few messages of the chat. That can include an earlier message that triggered the crisis check.
- **Nothing is saved.** Your chat is gone when the session ends.

## Roadmap

- [ ] Journal-style training data for implied feelings and negation
- [ ] A small LLM fine-tuned with QLoRA, so replies can be generated locally
- [ ] Saved entries, mood trends and memory of past entries

## Data

- [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (Google Research), for the current model
- [Emotions Dataset for NLP](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) (Kaggle), for the original BiLSTM

## Author

Built by [@javin1106](https://github.com/javin1106)
