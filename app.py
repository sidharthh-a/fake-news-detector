"""Fake News Detector: a Streamlit interface for a fine-tuned DistilBERT classifier."""

import html

import streamlit as st
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

MODEL_NAME = "sidharth-ai/fake-news-detector"
MAX_TOKENS = 128

EXAMPLES = {
    "Wire report": (
        "WASHINGTON (Reuters) - The Federal Reserve raised its benchmark interest rate "
        "by a quarter of a percentage point on Wednesday, a widely expected move that "
        "signals confidence in the labor market. Officials said future decisions would "
        "depend on incoming inflation data and that policy would stay restrictive until "
        "price growth returns to the two percent target."
    ),
    "Health claim": (
        "Doctors are hiding this one simple trick: drinking a glass of salt water every "
        "morning kills ninety-nine percent of viruses in the body within minutes. Big "
        "Pharma has banned this secret remedy from every hospital in the world."
    ),
    "Headline": "City council approves new bike lanes after record public turnout",
}

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }

    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1080px; }

    .hero {
        border-radius: 20px;
        padding: 2.1rem 2.2rem 1.9rem;
        background: linear-gradient(135deg, #1b1b3a 0%, #2d2a63 55%, #4a3f9f 100%);
        color: #f4f4ff;
        box-shadow: 0 18px 40px -24px rgba(27, 27, 58, 0.85);
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.72rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        font-weight: 600;
        color: #c9c4ff;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }
    .hero h1 { font-size: 2.05rem; line-height: 1.2; margin: 0 0 0.55rem; font-weight: 700; color: #fff; }
    .hero p { margin: 0; font-size: 1rem; line-height: 1.6; color: #d6d3f0; max-width: 62ch; }

    .verdict {
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin-top: 0.4rem;
        border: 1px solid;
    }
    .verdict .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; opacity: 0.75; }
    .verdict .title { font-size: 1.28rem; font-weight: 700; line-height: 1.3; margin: 0.15rem 0 0.4rem; }
    .verdict .note { font-size: 0.9rem; opacity: 0.85; margin: 0; }
    .verdict-real { background: #f0faf4; border-color: #b7e2c6; color: #14532d; }
    .verdict-fake { background: #fdf2f2; border-color: #f3c2c2; color: #7f1d1d; }

    .bar-wrap { margin-top: 0.9rem; }
    .bar-head { display: flex; justify-content: space-between; font-size: 0.83rem; font-weight: 500; color: #4b4b6b; margin-bottom: 0.3rem; }
    .bar-track { height: 9px; border-radius: 999px; background: #e8e6f5; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; }

    .info-card {
        border: 1px solid #e5e4f0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        background: #fbfbfe;
        height: 100%;
    }
    .info-card h4 { margin: 0 0 0.35rem; font-size: 0.95rem; color: #1b1b3a; }
    .info-card p { margin: 0; font-size: 0.85rem; line-height: 1.5; color: #5a5a75; }

    .hint { font-size: 0.82rem; color: #6b6b88; }
    section[data-testid="stSidebar"] { border-right: 1px solid #ecebf5; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the tokenizer and model once for the whole session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def positive_label_is_real(model) -> bool:
    """Return True when label id 1 means 'real'."""
    labels = getattr(model.config, "id2label", {}) or {}
    name = str(labels.get(1, "")).lower()
    if "fake" in name:
        return False
    return True


def bar(label: str, value: float, color: str) -> str:
    return (
        f'<div class="bar-wrap">'
        f'<div class="bar-head"><span>{html.escape(label)}</span>'
        f"<span>{value:.1f}%</span></div>"
        f'<div class="bar-track"><div class="bar-fill" '
        f'style="width:{max(value, 0.6):.2f}%;background:{color}"></div></div>'
        f"</div>"
    )


st.markdown(
    """
    <div class="hero">
      <div class="hero-badge">DistilBERT · 97.6% validation accuracy</div>
      <h1>Fake News Detector</h1>
      <p>Paste a news article or headline. A fine-tuned language model reads the wording
      and marks it as real or fake, with the confidence behind the call.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Model card")
    st.markdown(f"**Checkpoint** · `{MODEL_NAME}`")
    st.markdown("**Base** · DistilBERT (66M parameters)")
    st.markdown("**Training data** · ISOT fake and true news corpus")
    st.divider()
    cols = st.columns(2)
    cols[0].metric("Accuracy", "97.6%")
    cols[1].metric("F1 score", "97.5%")
    cols = st.columns(2)
    cols[0].metric("Precision", "96.1%")
    cols[1].metric("Recall", "98.9%")
    st.divider()
    st.caption(
        "This tool classifies language patterns. It does not check facts against live "
        "sources. Always read the original article and consult a trusted outlet."
    )

try:
    with st.spinner("Loading model…"):
        tokenizer, model, device = load_model()
except Exception as exc:  # noqa: BLE001 - show a readable message instead of a traceback
    st.error("The model could not be loaded. Check the network connection and reload the page.")
    st.caption(f"Details: {exc}")
    st.stop()

def analyse(text: str) -> dict:
    """Run the classifier and return percentages per class."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_TOKENS,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.nn.functional.softmax(logits, dim=1)[0]
    fake_p = float(probs[0]) * 100
    real_p = float(probs[1]) * 100
    if not positive_label_is_real(model):
        fake_p, real_p = real_p, fake_p

    return {"text": text, "real": real_p, "fake": fake_p}


def run_on_input() -> None:
    text = st.session_state.get("news_text", "")
    if not text.strip():
        st.session_state.result = None
        st.session_state.result_error = True
        return
    st.session_state.result_error = False
    st.session_state.result = analyse(text)


def run_on_sample() -> None:
    name = st.session_state.get("sample_pick")
    if not name:
        return
    st.session_state.result_error = False
    st.session_state.result = analyse(EXAMPLES[name])


def clear_all() -> None:
    st.session_state.news_text = ""
    st.session_state.sample_pick = None
    st.session_state.result = None
    st.session_state.result_error = False


detect_tab, about_tab = st.tabs(["Detect", "How it works"])

with detect_tab:
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.markdown("#### News text")
        st.pills(
            "Try a sample",
            list(EXAMPLES.keys()),
            selection_mode="single",
            key="sample_pick",
            on_change=run_on_sample,
        )

        text_input = st.text_area(
            "Paste news article or headline",
            key="news_text",
            height=220,
            placeholder="Copy the headline and a few paragraphs here…",
            label_visibility="collapsed",
        )
        words = len(text_input.split())
        st.markdown(
            f'<p class="hint">{words} words · the first {MAX_TOKENS} tokens are analysed</p>',
            unsafe_allow_html=True,
        )
        action_cols = st.columns([1, 1, 2])
        action_cols[0].button(
            "Analyze", type="primary", on_click=run_on_input, use_container_width=True
        )
        action_cols[1].button("Clear", on_click=clear_all, use_container_width=True)

    with right:
        st.markdown("#### Result")
        result = st.session_state.get("result")

        if st.session_state.get("result_error"):
            st.warning("Enter some text first.")

        if result:
            real_p = result["real"]
            fake_p = result["fake"]
            is_real = real_p >= fake_p
            confidence = max(real_p, fake_p)
            title = "Likely real news" if is_real else "Likely fake news"
            note = (
                "The wording matches patterns found in verified reporting."
                if is_real
                else "The wording matches patterns common in fabricated articles."
            )
            css_class = "verdict-real" if is_real else "verdict-fake"
            icon = "✓" if is_real else "!"
            snippet = result["text"].strip().replace("\n", " ")
            if len(snippet) > 110:
                snippet = snippet[:110] + "…"

            st.markdown(
                f'<div class="verdict {css_class}">'
                f'<div class="label">{icon} Verdict</div>'
                f'<div class="title">{title}</div>'
                f'<p class="note">{note}</p>'
                f'<p class="note">Confidence: <strong>{confidence:.1f}%</strong></p>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                bar("Real", real_p, "linear-gradient(90deg,#34a853,#1a7f37)")
                + bar("Fake", fake_p, "linear-gradient(90deg,#ef6a6a,#c02626)"),
                unsafe_allow_html=True,
            )
            st.caption(f"Analysed: “{snippet}”")
            with st.expander("Raw scores"):
                st.json(
                    {
                        "real": round(real_p, 3),
                        "fake": round(fake_p, 3),
                        "device": str(device),
                    }
                )
        else:
            st.markdown(
                '<div class="info-card"><h4>No analysis yet</h4>'
                "<p>Paste some text and press Analyze, or pick a sample. The verdict "
                "and the confidence for each class appear here.</p></div>",
                unsafe_allow_html=True,
            )

with about_tab:
    st.markdown("#### How the model works")
    cols = st.columns(3, gap="large")
    cards = [
        ("1 · Text in", "Your text is cleaned and split into word pieces called tokens by the DistilBERT tokenizer."),
        ("2 · Model", "A DistilBERT classifier, fine-tuned on the ISOT fake and true news corpus, scores both classes."),
        ("3 · Verdict", "Softmax turns the scores into percentages. The higher class becomes the verdict."),
    ]
    for col, (heading, body) in zip(cols, cards):
        col.markdown(
            f'<div class="info-card"><h4>{heading}</h4><p>{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Limits")
    st.markdown(
        "- The model reads language patterns. It does not verify facts against live databases.\n"
        "- It sees only the first 128 tokens, so long articles are judged on their opening.\n"
        "- Training data bias can push the result. Well-written misinformation may look real.\n"
        "- Treat the output as a signal, not proof. Confirm with a trusted source."
    )
    st.markdown("#### Links")
    st.markdown(
        "- [Model on Hugging Face](https://huggingface.co/sidharth-ai/fake-news-detector)\n"
        "- [Live demo](https://fake-news-detector-jfiyyappx5hkqqjewkem6rk.streamlit.app/)"
    )
