"""Fake News Detector: a Streamlit interface for a fine-tuned DistilBERT classifier."""

import html

import streamlit as st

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
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #101828;
        --muted: #5d6470;
        --line: #e3e6eb;
        --panel: #f7f8fa;
        --navy: #1f3a5f;
    }

    html, body, [class*="css"] {
        font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
    .block-container { padding-top: 1.8rem; padding-bottom: 3.5rem; max-width: 1120px; }

    .page-head { border-bottom: 1px solid var(--line); padding-bottom: 1.4rem; margin-bottom: 0.4rem; }
    .page-kicker {
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        font-weight: 600;
        color: var(--muted);
        margin-bottom: 0.55rem;
    }
    .page-head h1 {
        font-size: 2rem;
        line-height: 1.2;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--ink);
        margin: 0 0 0.5rem;
    }
    .page-head p { margin: 0; font-size: 0.98rem; line-height: 1.6; color: var(--muted); max-width: 66ch; }

    .section-label {
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-weight: 600;
        color: var(--muted);
        margin: 0.2rem 0 0.6rem;
    }

    .panel {
        border: 1px solid var(--line);
        border-radius: 10px;
        background: #fff;
        padding: 1.25rem 1.35rem;
    }
    .panel-muted { background: var(--panel); }
    .panel h3 {
        margin: 0 0 0.35rem;
        font-size: 0.78rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        font-weight: 600;
        color: var(--muted);
    }
    .panel p { margin: 0; font-size: 0.9rem; line-height: 1.55; color: var(--muted); }

    .verdict-real { border-left: 4px solid #1f7a4d; }
    .verdict-fake { border-left: 4px solid #a3312b; }
    .verdict .class { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.01em; color: var(--ink); margin: 0.35rem 0 0.25rem; }
    .verdict .conf { font-size: 0.92rem; color: var(--muted); margin: 0 0 0.9rem; }
    .verdict .conf strong { color: var(--ink); }

    .bar-row { margin-top: 0.75rem; }
    .bar-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: var(--muted);
        margin-bottom: 0.28rem;
    }
    .bar-track { height: 8px; border-radius: 3px; background: #e9ecf1; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 3px; }

    .meta { font-size: 0.8rem; color: var(--muted); }
    .footnote { font-size: 0.78rem; line-height: 1.5; color: var(--muted); margin-top: 1rem; }

    .metric-row { display: flex; justify-content: space-between; padding: 0.42rem 0; border-bottom: 1px solid var(--line); font-size: 0.86rem; }
    .metric-row:last-child { border-bottom: none; }
    .metric-row span:first-child { color: var(--muted); }
    .metric-row span:last-child { font-weight: 600; color: var(--ink); }

    .step { border-left: 2px solid var(--line); padding: 0 0 1rem 1rem; }
    .step:last-child { padding-bottom: 0; }
    .step .num { font-size: 0.74rem; letter-spacing: 0.1em; text-transform: uppercase; font-weight: 600; color: var(--muted); }
    .step h4 { margin: 0.2rem 0 0.25rem; font-size: 0.98rem; color: var(--ink); }
    .step p { margin: 0; font-size: 0.88rem; line-height: 1.55; color: var(--muted); }

    section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
    [data-testid="stButton"] > button { min-width: 7.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the tokenizer and model once for the whole session."""
    import torch
    from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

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
    return "fake" not in name


def bar(label: str, value: float, color: str) -> str:
    return (
        '<div class="bar-row">'
        f'<div class="bar-head"><span>{html.escape(label)}</span>'
        f"<span>{value:.1f}%</span></div>"
        f'<div class="bar-track"><div class="bar-fill" '
        f'style="width:{max(value, 0.8):.2f}%;background:{color}"></div></div>'
        "</div>"
    )


def analyse(text: str) -> dict:
    """Run the classifier and return percentages per class."""
    import torch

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
    st.session_state.news_text = EXAMPLES[name]
    st.session_state.result = analyse(EXAMPLES[name])


def on_text_edit() -> None:
    """Drop the example highlight when the text no longer matches the example."""
    pick = st.session_state.get("sample_pick")
    if pick and st.session_state.get("news_text", "") != EXAMPLES[pick]:
        st.session_state.sample_pick = None


def clear_all() -> None:
    st.session_state.news_text = ""
    st.session_state.sample_pick = None
    st.session_state.result = None
    st.session_state.result_error = False


st.markdown(
    """
    <div class="page-head">
      <div class="page-kicker">DistilBERT text classification</div>
      <h1>Fake News Detector</h1>
      <p>Paste an article or a headline. A fine-tuned language model scores the wording
      and returns a verdict with the confidence for each class.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<p class="section-label">Model card</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="metric-row"><span>Checkpoint</span><span>fake-news-detector</span></div>'
        '<div class="metric-row"><span>Base model</span><span>DistilBERT</span></div>'
        '<div class="metric-row"><span>Parameters</span><span>66M</span></div>'
        '<div class="metric-row"><span>Training data</span><span>ISOT corpus</span></div>'
        '<div class="metric-row"><span>Input limit</span><span>128 tokens</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-label" style="margin-top:1.4rem">Validation metrics</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="metric-row"><span>Accuracy</span><span>97.6%</span></div>'
        '<div class="metric-row"><span>F1 score</span><span>97.5%</span></div>'
        '<div class="metric-row"><span>Precision</span><span>96.1%</span></div>'
        '<div class="metric-row"><span>Recall</span><span>98.9%</span></div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "This tool classifies language patterns. It does not check facts against live "
        "sources. Always read the original article and consult a trusted outlet."
    )

try:
    with st.spinner("Loading model"):
        tokenizer, model, device = load_model()
except Exception as exc:  # noqa: BLE001 - show a readable message instead of a traceback
    st.error(
        "The model could not be loaded. The service may be missing its dependencies or "
        "the model host is unreachable. Reload the page in a moment."
    )
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

detect_tab, about_tab = st.tabs(["Detect", "How it works"])

with detect_tab:
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.markdown('<p class="section-label">Article text</p>', unsafe_allow_html=True)
        st.pills(
            "Examples",
            list(EXAMPLES.keys()),
            selection_mode="single",
            key="sample_pick",
            on_change=run_on_sample,
        )

        text_input = st.text_area(
            "Paste an article or a headline",
            key="news_text",
            on_change=on_text_edit,
            height=230,
            placeholder="Paste the headline and a few paragraphs here.",
            label_visibility="collapsed",
        )
        words = len(text_input.split())
        st.markdown(
            f'<p class="meta">{words} words. The first {MAX_TOKENS} tokens are analysed.</p>',
            unsafe_allow_html=True,
        )
        action_cols = st.columns(2)
        action_cols[0].button(
            "Analyze", type="primary", on_click=run_on_input, use_container_width=True
        )
        action_cols[1].button("Clear", on_click=clear_all, use_container_width=True)

    with right:
        st.markdown('<p class="section-label">Result</p>', unsafe_allow_html=True)
        result = st.session_state.get("result")

        if st.session_state.get("result_error"):
            st.warning("Enter some text first.")

        if result:
            real_p = result["real"]
            fake_p = result["fake"]
            is_real = real_p >= fake_p
            confidence = max(real_p, fake_p)
            verdict = "Real news" if is_real else "Fake news"
            note = (
                "The wording matches patterns found in verified reporting."
                if is_real
                else "The wording matches patterns common in fabricated articles."
            )
            css_class = "verdict-real" if is_real else "verdict-fake"
            snippet = result["text"].strip().replace("\n", " ")
            if len(snippet) > 110:
                snippet = snippet[:110] + "..."

            st.markdown(
                f'<div class="panel verdict {css_class}">'
                '<h3>Verdict</h3>'
                f'<div class="class">{verdict}</div>'
                f'<p class="conf">Confidence: <strong>{confidence:.1f}%</strong></p>'
                f'<p>{note}</p>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                bar("Real", real_p, "#1f7a4d") + bar("Fake", fake_p, "#a3312b"),
                unsafe_allow_html=True,
            )
            st.caption(f'Analysed: "{snippet}"')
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
                '<div class="panel panel-muted"><h3>No result yet</h3>'
                "<p>Paste some text and press Analyze, or pick an example. The verdict "
                "and the confidence for each class appear here.</p></div>",
                unsafe_allow_html=True,
            )

with about_tab:
    st.markdown('<p class="section-label">How the model works</p>', unsafe_allow_html=True)
    steps = [
        ("Step 1", "Text in", "The text is cleaned and split into word pieces, called tokens, by the DistilBERT tokenizer."),
        ("Step 2", "Classification", "A DistilBERT classifier, fine-tuned on the ISOT fake and true news corpus, scores both classes."),
        ("Step 3", "Verdict", "A softmax function turns the scores into percentages. The higher class becomes the verdict."),
    ]
    cols = st.columns(3, gap="large")
    for col, (num, heading, body) in zip(cols, steps):
        col.markdown(
            f'<div class="step"><div class="num">{num}</div>'
            f"<h4>{heading}</h4><p>{body}</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-label" style="margin-top:1.6rem">Limits</p>', unsafe_allow_html=True)
    st.markdown(
        "- The model reads language patterns. It does not verify facts against live databases.\n"
        "- It sees only the first 128 tokens, so long articles are judged on their opening.\n"
        "- Training data bias can push the result. Well-written misinformation may look real.\n"
        "- Treat the output as a signal, not proof. Confirm with a trusted source."
    )
    st.markdown('<p class="section-label" style="margin-top:1.2rem">Links</p>', unsafe_allow_html=True)
    st.markdown(
        "- [Model on Hugging Face](https://huggingface.co/sidharth-ai/fake-news-detector)\n"
        "- [Live demo](https://fake-news-detector-jfiyyappx5hkqqjewkem6rk.streamlit.app/)"
    )
