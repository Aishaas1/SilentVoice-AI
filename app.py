"""Run with streamlit run app.py."""

from pathlib import Path

import streamlit as st

from lipreading import extract_features, rank_phrases

st.set_page_config(page_title="SilentVoice AI", page_icon="🎞️")
st.markdown("""<style>
.stApp {direction: rtl; background: #101827; color: #edf3fa;}
[data-testid="stHeader"] {background: #101827;}
[data-testid="stMainBlockContainer"] {max-width: 740px;}
h1, h2, h3, p, label {color: #edf3fa !important;}
[data-testid="stFileUploaderDropzone"] {direction: ltr;}
</style>""", unsafe_allow_html=True)
st.title("SilentVoice AI")
st.write("تعرّف على عبارات عربية قصيرة من حركة شفتيك باستخدام أمثلة من تصويرك.")
st.session_state.setdefault("examples", [])
examples = st.session_state.examples
formats = ["mp4", "mov", "avi", "webm"]

st.subheader("١. أضف أمثلة")
st.caption("صوّر مقاطع من ثانية إلى خمس ثوانٍ. اجعل وجهك باتجاه الكاميرا وصوّر عدة أمثلة لكل عبارة.")
with st.form("training"):
    phrase = st.text_input("العبارة العربية", max_chars=80, placeholder="مثال: مساء الخير")
    samples = st.file_uploader("مقاطع العبارة", type=formats, accept_multiple_files=True)
    add = st.form_submit_button("أضف الأمثلة")
if add:
    label = " ".join(phrase.split())
    if not label or not samples:
        st.error("اكتب العبارة واختر مقطعًا واحدًا على الأقل.")
    elif len(examples) + len(samples) > 100:
        st.error("يمكن حفظ ١٠٠ مثال في الجلسة.")
    else:
        for sample in samples:
            try:
                sequence = extract_features(sample.getvalue(), Path(sample.name).suffix)
            except ValueError as error:
                st.error(f"{sample.name} — {error}")
                continue
            examples.append((label, sequence))

labels = sorted({label for label, _ in examples})
if labels:
    st.write("العبارات المسجّلة")
    st.write(" · ".join(f"{label} ({sum(name == label for name, _ in examples)})" for label in labels))
    if st.button("احذف أمثلة الجلسة"):
        examples.clear()
        st.rerun()

st.subheader("٢. جرّب مقطعًا جديدًا")
st.caption("أضف عبارتين مختلفتين على الأقل. استخدم مقطعًا جديدًا لنفس الشخص ومن زاوية التصوير نفسها.")
clip = st.file_uploader("مقطع التجربة", type=formats, key="query")
if st.button("تعرّف على العبارة", type="primary", disabled=len(labels) < 2 or clip is None):
    try:
        query = extract_features(clip.getvalue(), Path(clip.name).suffix)
    except ValueError as error:
        st.error(str(error))
    else:
        ranked = rank_phrases(query, examples)
        if ranked[0][1] >= .9 * ranked[1][1]:
            st.warning("الحركة متشابهة بين أكثر من عبارة. جرّب تصوير المقطع مجددًا أو أضف أمثلة.")
        else:
            st.caption("العبارة الأقرب")
            st.success(ranked[0][0])
