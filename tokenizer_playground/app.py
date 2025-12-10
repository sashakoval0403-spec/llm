import streamlit as st
from tokenizer import UnifiedTokenizer

st.set_page_config(page_title="Tokenization Playground", layout="wide")

tok = UnifiedTokenizer()

st.title("🔤 Tokenization Playground")
st.markdown("Understand how an LLM sees your text — token by token.")

text = st.text_area("Enter text:", "hello, world!")

if st.button("Tokenize!"):
    ids, decoded = tok.encode(text)

    st.subheader("🔢 Token IDs")
    st.code(ids)

    st.subheader("🧩 Tokens")
    colored = [
        f"<span style='padding:4px; border-radius:6px; background:#eee; margin:2px;'>{t}</span>"
        for t in decoded
    ]
    st.markdown(" ".join(colored), unsafe_allow_html=True)

    st.subheader("🔁 Decoded Back")
    st.code(tok.decode(ids))

    st.subheader("📏 Token Count")
    st.write(len(ids))
