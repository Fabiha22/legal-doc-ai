import streamlit as st
import requests

API = "http://localhost:8000"
st.set_page_config(page_title="Legal Doc AI", layout="wide")
st.title("Legal Document AI — Pearson Specter Litt")

tab1, tab2, tab3 = st.tabs(["Upload & Draft", "Review & Edit", "Learned Patterns"])

with tab1:
    uploaded = st.file_uploader("Upload a legal PDF", type=["pdf"])
    if uploaded and st.button("Process & Generate Draft"):
        with st.spinner("Processing document..."):
            resp = requests.post(f"{API}/upload", files={"file": uploaded})
            if resp.ok:
                doc_data = resp.json()
                st.session_state["doc_id"] = doc_data["doc_id"]
                st.success(f"Processed! Confidence: {doc_data['confidence']}")
                st.json(doc_data["structured_fields"])
            else:
                st.error(resp.text)

        if "doc_id" in st.session_state:
            with st.spinner("Generating grounded draft..."):
                resp2 = requests.post(
                    f"{API}/draft",
                    json=[st.session_state["doc_id"]]
                )
                if resp2.ok:
                    data = resp2.json()
                    st.session_state["draft"] = data
                    st.subheader("Generated Draft")
                    st.markdown(data["content"])
                    st.caption(f"Grounded on {data['evidence_count']} evidence passages")

with tab2:
    if "draft" not in st.session_state:
        st.info("Generate a draft first in the Upload tab.")
    else:
        draft = st.session_state["draft"]
        st.subheader("Edit the Draft")
        edited = st.text_area("Operator edit:", value=draft["content"], height=400)
        if st.button("Submit Edit & Learn"):
            with st.spinner("Learning from your edits..."):
                resp = requests.post(f"{API}/edit", json={
                    "draft_id": draft["draft_id"],
                    "original": draft["content"],
                    "edited": edited,
                })
                if resp.ok:
                    result = resp.json()
                    if result["learned"]:
                        st.success(f"Learned: {result['learned']}")
                    else:
                        st.info("No distinct pattern found in this edit.")

with tab3:
    resp = requests.get(f"{API}/patterns")
    if resp.ok:
        patterns = resp.json()
        if patterns:
            for p in patterns:
                st.info(f"{p['instruction']}")
        else:
            st.write("No patterns learned yet. Submit some operator edits first!")