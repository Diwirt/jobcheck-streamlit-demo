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
    "Average precision": ("Average Precision", "Summarizes precision across levels of recall."),
    "F1 score": ("F1-score", "Balances precision and recall in a single score."),
    "Precision": ("Precision", "Of the ads flagged, how many were fraudulent?"),
    "Recall": ("Recall", "Of all fraudulent ads, how many were flagged?"),
    "ROC-AUC": ("ROC-AUC", "Measures how well the model ranks fraudulent ads above legitimate ones."),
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


def show_header():
    st.html(
        '<header class="app-header">'
        '<div class="masthead"><strong>JobCheck</strong><span>EMSCAD research demo</span></div>'
        '<h1>Fake job ad detector</h1>'
        '<p>Screen a job posting with DistilBERT and LightGBM.</p>'
        '</header>'
    )


def form():
    with st.container(key="posting_card"):
        st.html('<h2 class="section-title">Job posting</h2>')
        st.caption("Paste an ad or load a fictional example.")
        with st.container(key="examples", horizontal=True, vertical_alignment="center"):
            st.button("Suspicious offer", key="suspicious", on_click=load_posting, args=(SUSPICIOUS_POSTING,))
            st.button("Typical listing", key="typical", on_click=load_posting, args=(TYPICAL_POSTING,))
            st.button("Clear", key="clear", type="tertiary", on_click=load_posting, args=(EMPTY_POSTING,))

        with st.form("job_posting", border=False, enter_to_submit=False):
            title = st.text_input("Job title", placeholder="e.g. Customer service assistant", key="title")
            description = st.text_area(
                "Job description (required)", placeholder="Paste the job description here",
                height=128, key="description",
            )
            with st.expander("Additional listing details"):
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
                "Analyze posting", type="primary",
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
        st.html('<h2 class="section-title">Analysis</h2>')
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
            st.caption("Run an analysis to see the score and review cutoff.")
            return

        title, score = st.session_state.last_analysis
        flagged = " flagged" if score.flagged else ""
        status = "Flagged for review" if score.flagged else "Below review cutoff"
        st.html(
            f'<div class="result{flagged}" role="status">'
            f'<p class="analyzed-title">{escape(title)}</p>'
            f'<h3>{status}</h3>'
            f'<p class="score-value"><strong>{score.ensemble:.4f}</strong> Ensemble score</p>'
            '<div class="score-axis" aria-hidden="true">'
            f'<div class="score-track" style="--score:{score.ensemble:.4%};--cutoff:{score.threshold:.4%}">'
            '<i class="cutoff-mark"></i><i class="score-mark"></i></div>'
            '<div class="ticks"><span>0</span><span>0.5</span><span>1</span></div></div>'
            f'<p class="cutoff"><i aria-hidden="true"></i> Review cutoff <strong>{score.threshold:.4f}</strong></p>'
            '</div>'
            '<table class="data-table component-scores"><caption>Individual model scores</caption>'
            '<thead><tr><th scope="col">Model and inputs</th><th scope="col">Score</th></tr></thead>'
            '<tbody>'
            f'<tr><th scope="row">DistilBERT<small>Title and description</small></th><td>{score.distilbert:.4f}</td></tr>'
            f'<tr><th scope="row">LightGBM<small>Description and listing details</small></th><td>{score.lightgbm:.4f}</td></tr>'
            '</tbody></table>'
            '<p class="result-note">Scores run from 0 to 1 and are uncalibrated. Use them to prioritize review.</p>'
        )


def show_evaluation():
    summary, confusion, holdout = get_evaluation()
    tn = int(confusion["Tikri teisingai"])
    fp = int(confusion["Netikri aliarmai"])
    fn = int(confusion["Praleisti sukčiai"])
    tp = int(confusion["Pagauti sukčiai"])
    fraud_total = tp + fn
    total = tn + fp + fraud_total

    chart_col, counts_col = st.columns([1.37, 1], gap="medium")
    with chart_col, st.container(key="comparison_card"):
        st.html('<h2 class="section-title">Model comparison</h2>')
        st.caption(f"Five-fold cross-validation on {total:,} postings. Mean ± standard deviation.")
        metric = st.selectbox("Evaluation metric", METRICS.keys(), key="metric")
        metric_key, definition = METRICS[metric]
        st.caption(definition)
        scores = summary.loc[metric_key]
        chart_rows = []
        for model, value in scores.iloc[::-1].items():
            mean, spread = value.split(" ± ")
            tone = "ensemble-bar" if model == "Ensemble" else ""
            chart_rows.append(
                f'<div class="chart-row {tone}"><span class="chart-name">{escape(model)}</span>'
                f'<div class="bar" aria-hidden="true"><i style="--width:{float(mean):.1f}%"></i></div>'
                f'<strong>{float(mean):.1f}% <small>± {float(spread):.1f}</small></strong></div>'
            )
        st.html(
            '<div class="comparison-chart" aria-label="' + escape(metric) + '">'
            + ''.join(chart_rows)
            + '<div class="chart-row"><div class="ticks" aria-hidden="true">'
            '<span>0%</span><span>50%</span><span>100%</span></div></div></div>'
        )

    with counts_col, st.container(key="counts_card"):
        st.html('<h2 class="section-title">Ensemble outcomes</h2>')
        st.caption("Predictions pooled across the five test folds.")
        st.html(
            f'<div class="outcome-lede"><strong>{tp:,} of {fraud_total:,}</strong><span>fraudulent ads flagged</span></div>'
            '<table class="data-table outcome-table">'
            '<thead><tr><th scope="col">Actual label</th><th scope="col">Flagged</th>'
            '<th scope="col">Below cutoff</th></tr></thead><tbody>'
            f'<tr><th scope="row">Fraudulent</th><td>{tp:,}</td><td class="error-count">{fn:,}</td></tr>'
            f'<tr><th scope="row">Legitimate</th><td class="error-count">{fp:,}</td><td>{tn:,}</td></tr>'
            '</tbody></table>'
            f'<p class="result-note">{fn:,} fraudulent ads were missed and {fp:,} legitimate ads were flagged.</p>'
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
    st.set_page_config(page_title="JobCheck · Fake job ad detector", layout="wide")
    st.html(ROOT / "style.css")
    show_header()
    detector_tab, evaluation_tab = st.tabs(["Live detector", "Model evaluation"])
    with detector_tab:
        show_analysis()
    with evaluation_tab:
        show_evaluation()


if __name__ == "__main__":
    main()
