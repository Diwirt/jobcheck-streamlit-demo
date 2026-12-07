"""Streamlit demo for the EMSCAD fake job ad detection project."""

import logging
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from examples import EMPTY_POSTING, SUSPICIOUS_POSTING, TYPICAL_POSTING


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "evaluation"
EXPERIENCE = (
    "", "Internship", "Entry level", "Associate", "Mid-Senior level", "Director",
    "Executive", "Not Applicable",
)
METRICS = {
    "Average precision": "Average Precision",
    "F1 score": "F1-score",
    "Precision": "Precision",
    "Recall": "Recall",
    "ROC-AUC": "ROC-AUC",
}
LOG = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def get_detector():
    from detector import load_detector

    return load_detector()


@st.cache_data
def get_evaluation():
    cv = pd.read_csv(RESULTS / "cv_summary_mean_std.csv", index_col=0).rename(
        columns={"LR (v1)": "Logistic regression", "MLP (v1)": "MLP",
                 "LightGBM (v2)": "LightGBM", "Derinys": "Ensemble"}
    )
    confusion = pd.read_csv(RESULTS / "cv_pooled_confusion.csv", index_col=0)["Derinys"]
    holdout = pd.read_csv(RESULTS / "test_results.csv", index_col=0).iloc[:, -1]
    return cv, confusion, holdout


def load_posting(posting):
    st.session_state.update(EMPTY_POSTING | posting)
    st.session_state.pop("last_analysis", None)


def show_hero():
    st.html(
        '<header class="topline"><span class="brand"><i class="brand-mark" aria-hidden="true"></i>'
        '<span>JobCheck</span></span><span class="project-name">EMSCAD project demo</span></header>'
        '<section class="hero" aria-labelledby="page-title">'
        '<div class="hero-copy"><h1 id="page-title">Fake job ad detector</h1>'
        '<p>Score a job posting with DistilBERT and LightGBM, then see how the models '
        'performed on the EMSCAD dataset.</p></div>'
        '<div class="hero-graphic" aria-hidden="true"><div class="orbit"><i></i><i></i></div></div>'
        '</section>'
    )


def form():
    with st.container(key="posting_card"):
        st.html('<h2 class="card-title">Job posting</h2>')
        st.caption("Start with a fictional example or enter your own posting.")
        with st.container(key="examples", horizontal=True, vertical_alignment="center"):
            st.button("Suspicious offer", key="suspicious", on_click=load_posting, args=(SUSPICIOUS_POSTING,))
            st.button("Typical listing", key="typical", on_click=load_posting, args=(TYPICAL_POSTING,))
            st.button("Clear", key="clear", type="tertiary", on_click=load_posting, args=(EMPTY_POSTING,))

        with st.form("job_posting", border=False, enter_to_submit=False):
            title = st.text_input("Job title", placeholder="e.g. Customer service assistant", key="title")
            description = st.text_area(
                "Job description", placeholder="Paste the responsibilities and any application instructions…",
                height=150, key="description",
            )
            with st.expander("Additional listing details", icon=":material/tune:"):
                company_profile = st.text_area("Company profile", height=90, key="company_profile")
                requirements = st.text_area("Requirements", height=90, key="requirements")
                benefits = st.text_area("Benefits", height=90, key="benefits")
                experience = st.selectbox(
                    "Required experience", EXPERIENCE, key="required_experience",
                    format_func=lambda level: level or "Not specified",
                )
                st.caption("Select the details that appear in the posting.")
                remote = st.checkbox("Remote work", key="telecommuting")
                logo = st.checkbox("Company logo", key="has_company_logo")
                questions = st.checkbox("Screening questions", key="has_questions")

            submitted = st.form_submit_button(
                "Analyze posting", type="primary", icon=":material/search:", width="stretch",
            )
        if submitted and not description.strip():
            st.warning("Enter a job description before scoring.")
        posting = {
            "title": title, "description": description, "company_profile": company_profile,
            "requirements": requirements, "benefits": benefits, "required_experience": experience,
            "telecommuting": remote, "has_company_logo": logo, "has_questions": questions,
        }
        return submitted, posting


def show_analysis():
    input_col, result_col = st.columns([1.37, 1], gap="medium")
    with input_col:
        submitted, posting = form()

    with result_col, st.container(key="analysis_card"):
        st.html('<h2 class="card-title">Analysis</h2>')
        if submitted:
            st.session_state.pop("last_analysis", None)
            if posting["description"].strip():
                try:
                    with st.spinner("Scoring the posting…"):
                        score = get_detector().score(posting)
                except Exception:
                    LOG.exception("Could not score the job posting")
                    st.error("The models could not score this posting. Check the Streamlit logs for details.")
                    return
                title = posting["title"].strip() or "Untitled posting"
                st.session_state.last_analysis = (title, score)

        if "last_analysis" not in st.session_state:
            st.html(
                '<div class="empty-result">'
                '<div class="dial" aria-hidden="true"><div class="dial-inner"><i class="scan-icon"></i></div></div>'
                '<h3>Ready to analyze</h3>'
                '<p>Submit a posting to see its ensemble fraud score and how each model scored it.</p>'
                '</div>'
            )
        else:
            title, score = st.session_state.last_analysis
            status = "Flagged for review" if score.flagged else "Below the fraud cutoff"
            tone = "flagged" if score.flagged else "below-cutoff"
            st.html(
                f'<div class="scored-result {tone}" role="status">'
                f'<p class="analyzed-title">{escape(title)}</p>'
                f'<div class="dial" style="--sweep: {score.ensemble * 360:.3f}deg">'
                f'<div class="dial-inner"><strong>{score.ensemble:.1%}</strong><span>Ensemble score</span></div></div>'
                f'<h3 class="result-status">{status}</h3>'
                f'<p class="cutoff">Decision cutoff {score.threshold:.2%}</p>'
                '</div>'
            )
            st.html('<div class="score-breakdown">'
                    + score_bar("DistilBERT", score.distilbert)
                    + score_bar("LightGBM", score.lightgbm)
                    + '</div>')
        st.html('<p class="result-note">A model score is one signal. Employer verification is separate.</p>')


def score_bar(label, score):
    return (
        f'<div class="score-line"><span>{label}</span><strong>{score:.1%}</strong>'
        f'<div class="bar" aria-hidden="true"><i style="--width:{score:.3%}"></i></div></div>'
    )


def show_evaluation():
    summary, confusion, holdout = get_evaluation()
    tn = int(confusion["Tikri teisingai"])
    fp = int(confusion["Netikri aliarmai"])
    fn = int(confusion["Praleisti sukčiai"])
    tp = int(confusion["Pagauti sukčiai"])
    total = tn + fp + fn + tp

    chart_col, counts_col = st.columns([1.37, 1], gap="medium")
    with chart_col, st.container(key="comparison_card"):
        st.html('<h2 class="card-title">Model comparison</h2>')
        st.caption(f"Five-fold cross-validation on {total:,} postings. Values show mean ± standard deviation.")
        metric = st.selectbox("Evaluation metric", METRICS.keys(), key="metric", label_visibility="collapsed")
        scores = summary.loc[METRICS[metric]]
        chart_rows = []
        for model, value in scores.iloc[::-1].items():
            mean, spread = value.split(" ± ")
            tone = "ensemble-bar" if model == "Ensemble" else ""
            chart_rows.append(
                f'<div class="chart-row {tone}"><span class="chart-name">{escape(model)}</span>'
                f'<div class="bar" aria-hidden="true"><i style="--width:{float(mean):.1f}%"></i></div>'
                f'<strong>{float(mean):.1f}% <small>± {float(spread):.1f}</small></strong></div>'
            )
        st.html('<div class="comparison-chart" aria-label="' + escape(metric) + '">'
                + ''.join(chart_rows) + '</div>')

    with counts_col, st.container(key="counts_card"):
        st.html('<h2 class="card-title">Ensemble outcomes</h2>')
        st.caption("Predictions pooled across the five test folds.")
        st.html(
            f'<p class="outcome-lede"><strong>{(tp + fn) / total:.1%}</strong> of postings were fraudulent</p>'
            '<div class="outcomes">'
            f'<div><span>Fraudulent ads flagged</span><strong>{tp:,}</strong></div>'
            f'<div><span>Fraudulent ads missed</span><strong>{fn:,}</strong></div>'
            f'<div><span>Real ads cleared</span><strong>{tn:,}</strong></div>'
            f'<div><span>Real ads flagged</span><strong>{fp:,}</strong></div>'
            '</div>'
        )

    with st.expander("Full cross-validation metrics"):
        st.caption("Metric values are percentages. Standard deviations are in percentage points.")
        st.dataframe(summary, width="stretch")

    with st.expander("Demo model and evaluation setup"):
        st.markdown(
            "The live detector uses the saved models from the project's 70% training, 15% validation, "
            "and 15% test split. The cross-validation results above come from models trained separately for each fold."
        )
        st.markdown(
            f"On the single test split, the ensemble reached **{holdout['F1-score']:.1%} F1** and "
            f"**{holdout['Average Precision']:.1%} average precision**."
        )
        st.markdown(
            "DistilBERT reads up to 256 tokens from the title and description. LightGBM uses the description, "
            "company profile, requirements, benefits, experience level, and the three listing flags. "
            "The ensemble blends their log-odds with weights of 20% and 80%, respectively."
        )


def main():
    st.set_page_config(page_title="JobCheck · Fake job ad detector", page_icon="🔎", layout="wide")
    st.html(ROOT / "style.css")
    show_hero()
    detector_tab, evaluation_tab = st.tabs(["Live detector", "Model evaluation"])
    with detector_tab:
        show_analysis()
    with evaluation_tab:
        show_evaluation()


if __name__ == "__main__":
    main()
