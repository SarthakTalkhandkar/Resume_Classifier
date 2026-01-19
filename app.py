import streamlit as st
import pickle
from docx import Document

# Load model and vectorizer
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))
model = pickle.load(open("models/resume_classifier.pkl", "rb"))

# Function to read DOCX resume
def read_docx(file):
    doc = Document(file)
    return " ".join([para.text for para in doc.paragraphs])

# App title
st.set_page_config(page_title="Resume Classifier", layout="centered")
st.title("📄 Resume Classification App")
st.write("Upload a resume or paste text to predict job category")

# Upload resume
uploaded_file = st.file_uploader("Upload Resume (.docx)", type=["docx"])

# Text input
resume_text = st.text_area("OR paste resume text here")

if st.button("Predict"):
    if uploaded_file is not None:
        text = read_docx(uploaded_file)
    else:
        text = resume_text

    if text.strip() == "":
        st.warning("Please upload a resume or paste text.")
    else:
        text_vector = tfidf.transform([text])
        prediction = model.predict(text_vector)[0]

        st.success(f"✅ Predicted Job Category: **{prediction}**")
