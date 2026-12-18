"""Entry point for Streamlit Community Cloud: `streamlit run app/streamlit_app.py`."""

import streamlit as st

st.set_page_config(page_title="Readmission risk", layout="wide")

pages = [
    st.Page("pages/1_Score_a_patient.py", title="Score a patient", default=True),
    st.Page("pages/2_Choose_the_threshold.py", title="Choose the threshold"),
    st.Page("pages/3_Fairness.py", title="Fairness"),
    st.Page("pages/4_About.py", title="About the model"),
]
st.navigation(pages, position="top").run()
