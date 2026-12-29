import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.config import MODEL_PATH
from src.predict import load_model, predict

st.set_page_config(page_title="সত্য যাচাই", page_icon="🔍")
st.title("🔍 সত্য যাচাই")
st.caption("বাংলা খবরের লেখার ধরন বিশ্লেষণ। এটি তথ্য যাচাই (fact check) নয়।")

if not MODEL_PATH.exists():
    st.error("Model পাওয়া যায়নি। আগে চালান: python -m src.train")
    st.stop()

bundle = st.cache_resource(load_model)()
headline = st.text_input("শিরোনাম")
content = st.text_area("খবরের বিস্তারিত", height=220)

if st.button("যাচাই করুন", type="primary"):
    try:
        result = predict(bundle, headline, content)
    except ValueError:
        st.warning("শিরোনাম বা বিস্তারিত লিখুন।")
        st.stop()
    if result["label"] == "fake":
        st.error("সন্দেহজনক: ভুয়া খবরের সাথে মিল আছে")
    else:
        st.success("নির্ভরযোগ্য খবরের ধরনের সাথে মিল আছে")
    st.metric("Fake score", f"{result['fake_score']:.2f}")
    for title, key in (("ভুয়ার দিকে", "towards_fake"), ("আসলের দিকে", "towards_authentic")):
        st.subheader(title)
        st.dataframe(pd.DataFrame(result["explanation"][key], columns=["শব্দ", "প্রভাব"]),
                     hide_index=True)
