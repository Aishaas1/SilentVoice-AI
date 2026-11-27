"""Run with streamlit run app.py."""

from pathlib import Path

import streamlit as st

from classifier import train_classifier
from experiment import compare_models
from lipreading import extract_features, predict_phrase
from profiles import MAX_EXAMPLES, export_profile, import_profile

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
    elif len(examples) + len(samples) > MAX_EXAMPLES:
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
    st.download_button(
        "حمّل نسخة من الأمثلة",
        data=export_profile(examples),
        file_name="silentvoice-profile.json",
        mime="application/json",
    )
    if st.button("احذف أمثلة الجلسة"):
        examples.clear()
        st.rerun()

with st.expander("استعد أمثلة محفوظة"):
    st.caption("الاستعادة تستبدل أمثلة الجلسة الحالية بملف الأمثلة المحفوظ.")
    profile = st.file_uploader("ملف الأمثلة", type=["json"], key="profile")
    if st.button("استعد الأمثلة", disabled=profile is None):
        try:
            restored_examples = import_profile(profile.getvalue())
        except ValueError as error:
            st.error(str(error))
        else:
            examples[:] = restored_examples
            st.rerun()

st.subheader("٢. جرّب مقطعًا جديدًا")
st.caption("أضف عبارتين مختلفتين على الأقل. استخدم مقطعًا جديدًا لنفس الشخص ومن زاوية التصوير نفسها.")
method = st.radio("طريقة التعرّف", ["مطابقة أقرب مثال", "المصنّف المدرّب"], horizontal=True)
clip = st.file_uploader("مقطع التجربة", type=formats, key="query")
if st.button("تعرّف على العبارة", type="primary", disabled=len(labels) < 2 or clip is None):
    try:
        query = extract_features(clip.getvalue(), Path(clip.name).suffix)
    except ValueError as error:
        st.error(str(error))
    else:
        if method == "المصنّف المدرّب":
            prediction = train_classifier(examples).predict(query)
        else:
            prediction = predict_phrase(query, examples)
        if prediction is None:
            st.warning("الحركة متشابهة بين أكثر من عبارة. جرّب تصوير المقطع مجددًا أو أضف أمثلة.")
        else:
            st.caption("العبارة الأقرب")
            st.success(prediction)


st.subheader("٣. قارني طريقتَي التعرّف")
st.caption("أضيفي ثلاث تسجيلات مختلفة على الأقل لكل عبارة. تُحجز مقاطع من كل عبارة للاختبار.")
if st.button("شغّلي المقارنة", disabled=len(labels) < 2):
    try:
        train_count, test_count, matrices = compare_models(examples)
    except ValueError as error:
        st.error(str(error))
    else:
        st.write(f"مقاطع التدريب: {train_count} · مقاطع الاختبار: {test_count}")
        for name, matrix in matrices.items():
            st.markdown(f"**{name}**")
            correct = sum(matrix[phrase, phrase] for phrase in labels)
            st.metric("نسبة التعرف الصحيح", f"{correct / test_count:.0%}", f"{correct}/{test_count}")
            st.table([
                {"العبارة الفعلية": phrase, "العبارة المتوقعة": guess or "ملتبسة", "عدد المقاطع": count}
                for (phrase, guess), count in matrix.items()
            ])
