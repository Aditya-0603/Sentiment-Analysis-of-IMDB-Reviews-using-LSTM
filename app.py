# app.py
import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("sentiment_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

st.title("Sentiment Analysis App")

text = st.text_area("Enter review")

if st.button("Predict"):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=100)
    pred = model.predict(padded)[0][0]

    if pred > 0.5:
        st.success(f"Positive ({pred:.2%})")
    else:
        st.error(f"Negative ({(1-pred):.2%})")
