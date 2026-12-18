import streamlit as st
import ui

ui.setup("About the model")
card = (ui.ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
st.markdown(card.split("\n", 1)[1])  # drop the card's own title; the page has one
