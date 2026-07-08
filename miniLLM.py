import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Text Generator", page_icon="📝")

@st.cache_resource
def load_model():
    return pipeline("text-generation", model="gpt2")

generator = load_model()

st.title("Text Generation with LLM")
st.write("Enter a prompt and generate new text using GPT-2.")

prompt = st.text_area("Prompt", value="Once upon a time")

max_new_tokens = st.slider("Max new tokens", 20, 200, 80)
temperature = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)

if st.button("Generate"):
    if prompt.strip():
        with st.spinner("Generating..."):
            result = generator(
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=1
            )
        st.subheader("Generated Text")
        st.write(result[0]["generated_text"])
    else:
        st.warning("Please enter a prompt.")