"""Run with streamlit run app.py."""

from collections import Counter
from pathlib import Path

import streamlit as st

from browser_tools import decode_recording, record_video, speak_button
from classifier import train_classifier
from experiment import compare_models, compare_participants
from lipreading import extract_features, predict_phrase
from profiles import MAX_EXAMPLES, export_profile, read_profile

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
st.session_state.setdefault("participants", [""] * len(examples))
st.session_state.setdefault("feature_mode", "haar")
participants = st.session_state.participants
feature_labels = {"haar": "قص منطقة الفم", "landmarks": "معالم الشفاه"}
mode = st.session_state.feature_mode if examples else st.selectbox(
    "استخراج الحركة", options=list(feature_labels), format_func=feature_labels.get
)
if examples:
    st.caption(f"استخراج الحركة في هذه المجموعة: {feature_labels[mode]}")
formats = ["mp4", "mov", "avi", "webm"]

st.subheader("١. أضف أمثلة")
st.caption("صوّر مقاطع من ثانية إلى خمس ثوانٍ. اجعل وجهك باتجاه الكاميرا وصوّر عدة أمثلة لكل عبارة.")
with st.form("training"):
    phrase = st.text_input("العبارة العربية", max_chars=80, placeholder="مثال: مساء الخير")
    participant = st.text_input("رمز المشارك", max_chars=32, placeholder="P01")
    samples = st.file_uploader("مقاطع العبارة", type=formats, accept_multiple_files=True)
    add = st.form_submit_button("أضف الأمثلة")
if add:
    label = " ".join(phrase.split())
    if not label or not samples:
        st.error("اكتب العبارة واختر مقطعًا واحدًا على الأقل.")
    elif len(examples) + len(samples) > MAX_EXAMPLES:
        st.error(f"يمكن حفظ {MAX_EXAMPLES} مثالًا في الجلسة.")
    else:
        st.session_state.pop("prediction", None)
        for sample in samples:
            try:
                sequence = extract_features(sample.getvalue(), Path(sample.name).suffix, mode)
            except ValueError as error:
                st.error(f"{sample.name} — {error}")
                continue
            examples.append((label, sequence))
            participants.append(participant.strip().upper())
            st.session_state.feature_mode = mode

labels = sorted({label for label, _ in examples})
if labels:
    st.write("العبارات المسجّلة")
    st.write(" · ".join(f"{label} ({sum(name == label for name, _ in examples)})" for label in labels))
    st.download_button(
        "حمّل نسخة من الأمثلة",
        data=export_profile(examples, participants, mode),
        file_name="silentvoice-profile.json",
        mime="application/json",
    )
    if st.button("احذف أمثلة الجلسة"):
        examples.clear()
        participants.clear()
        st.session_state.pop("prediction", None)
        st.rerun()

with st.expander("استعد أمثلة محفوظة"):
    st.caption("الاستعادة تستبدل أمثلة الجلسة الحالية بملف الأمثلة المحفوظ.")
    profile = st.file_uploader("ملف الأمثلة", type=["json"], key="profile")
    if st.button("استعد الأمثلة", disabled=profile is None):
        try:
            restored_examples, restored_participants, restored_mode = read_profile(profile.getvalue())
        except ValueError as error:
            st.error(str(error))
        else:
            examples[:] = restored_examples
            participants[:] = restored_participants
            st.session_state.feature_mode = restored_mode
            st.session_state.pop("prediction", None)
            st.rerun()

st.subheader("٢. جرّب مقطعًا جديدًا")
st.caption("أضف عبارتين مختلفتين على الأقل. استخدم مقطعًا جديدًا لنفس الشخص ومن زاوية التصوير نفسها.")
method = st.radio("طريقة التعرّف", ["مطابقة أقرب مثال", "المصنّف المدرّب"], horizontal=True)
source = st.radio("مصدر المقطع", ["رفع ملف", "الكاميرا"], horizontal=True)
clip = None
recording = None
if source == "الكاميرا":
    recording = record_video(key="camera-test")
else:
    clip = st.file_uploader("مقطع التجربة", type=formats, key="query")
if st.button("تعرّف على العبارة", type="primary", disabled=len(labels) < 2 or not (clip or recording)):
    st.session_state.pop("prediction", None)
    try:
        data, suffix = (clip.getvalue(), Path(clip.name).suffix) if clip else decode_recording(recording)
        query = extract_features(data, suffix, mode)
    except ValueError as error:
        st.error(str(error))
    else:
        if method == "المصنّف المدرّب":
            prediction = train_classifier(examples).predict(query, min_margin=.1)
        else:
            prediction = predict_phrase(query, examples)
        st.session_state.prediction = prediction

if "prediction" in st.session_state:
    prediction = st.session_state.prediction
    if prediction is None:
        st.warning("النتيجة ملتبسة. أعيدي التسجيل أمام الكاميرا بإضاءة ثابتة.")
    else:
        st.caption("العبارة المتوقعة")
        st.success(prediction)
        speak_button(prediction)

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


st.subheader("٤. اختبري على مشارك جديد")
st.caption("سجّلي كل عبارة لدى مشاركين مختلفين على الأقل واستخدمي رمزًا ثابتًا لكل مشارك.")
if st.button("قيّمي الأداء على المشاركين", disabled=len(labels) < 2):
    try:
        folds = compare_participants(examples, participants)
    except ValueError as error:
        st.error(str(error))
    else:
        rows = []
        totals = {}
        for participant, count, matrices in folds:
            for name, matrix in matrices.items():
                correct = sum(matrix[phrase, phrase] for phrase in labels)
                totals.setdefault(name, Counter()).update(matrix)
                rows.append({"المشارك المحجوز": participant, "الطريقة": name,
                             "صحيحة": correct, "اختبار": count, "الدقة": f"{correct / count:.1%}"})
        st.table(rows)
        for name, matrix in totals.items():
            total = sum(matrix.values())
            correct = sum(matrix[phrase, phrase] for phrase in labels)
            st.markdown(f"**{name}**")
            st.metric("الدقة الإجمالية عبر المشاركين", f"{correct / total:.1%}")
            st.table([
                {"العبارة الفعلية": phrase, "النتيجة": guess or "ملتبسة", "العدد": count}
                for (phrase, guess), count in sorted(matrix.items(), key=lambda item: -item[1])
            ])
