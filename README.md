# Fake News Detector for Students

An AI-powered Fake News Detection system built using DistilBERT and deployed via Streamlit Cloud.
The model classifies news articles as **Real** or **Fake** based on learned linguistic patterns.

---

## Live Demo

https://fake-news-detector-jfiyyappx5hkqqjewkem6rk.streamlit.app/

---

## Hugging Face Model

https://huggingface.co/sidharth-ai/fake-news-detector

---

## Interface

The app has two tabs.

- **Detect** — paste a headline or article, or press an example. The result panel shows the
  class, the confidence, and a separate score for both classes. *Raw scores* shows the
  exact numbers, and *Clear* resets the input.
- **How it works** — the three steps from text to verdict, the model limits, and links.

A sidebar shows the model card and the validation metrics. The page uses a custom
theme (`.streamlit/config.toml`) with a light layout and colour-coded result panels.

---

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The model (~260 MB) downloads from the Hugging Face Hub on first start and is cached
after that. A GPU is used when `torch.cuda.is_available()` is true.

---

## Dependencies

`requirements.txt` does not pin an old torch version. Torch 2.5 and older have no
wheel for Python 3.13, which runs on Streamlit Cloud. A pinned old torch makes the
install skip torch, and the app then fails with an `ImportError` from transformers.
`torch>=2.6` has wheels for Python 3.13.

---

## Project Overview

This project implements a transformer-based NLP classifier to detect fake news using a fine-tuned **DistilBERT** model.

The system was trained on the ISOT Fake and True News Dataset and optimized to reduce overfitting using:

- Stratified train-test split
- Backbone freezing
- Regularization (weight decay)
- Controlled training epochs

The final model was deployed using:

- Hugging Face Model Hub (for model hosting)
- Streamlit Cloud (for web interface deployment)

---

## Model Performance

- **Validation Accuracy:** 97.6%
- **F1 Score:** 97.5%
- **Precision:** 96.1%
- **Recall:** 98.9%

These results indicate strong classification performance while avoiding overfitting issues observed during initial experiments.

---

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Streamlit
- Hugging Face Hub
- Scikit-learn

---

## Project Structure

```
app.py                  Streamlit interface and inference
requirements.txt        Python dependencies
.streamlit/config.toml  Theme and server settings
```

---

## Deployment Architecture

User -> Streamlit Cloud -> Hugging Face Model Hub -> DistilBERT Inference

The model is hosted separately from the application, ensuring lightweight GitHub deployment and scalable inference.

---

## Limitations

- The model performs **linguistic pattern classification**, not real-time fact verification.
- It does not access live databases or official records.
- Only the first 128 tokens of the input reach the model, so long articles are judged on their opening.
- Performance is influenced by training dataset characteristics (ISOT dataset bias).
- Highly well-written misinformation may be misclassified.

This project demonstrates ML classification capabilities, not full fact-checking functionality.

---

## Future Improvements

- Integration with NewsAPI for real-time cross-checking
- Explainable AI features (attention visualization)
- Multi-dataset training for better generalization
- Confidence threshold calibration

---

## Author

**Sidharth**
Machine Learning & NLP Enthusiast
