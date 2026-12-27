"""Streamlit chat and explicit human refund approval controls."""
import uuid
import streamlit as st
from langgraph.types import Command
from app.graph import graph

st.set_page_config(page_title="Student Support Agent", page_icon="💬")
st.title("💬 Student Support Agent")
st.caption("Demo data only. Refund decisions never move real money.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = False

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(f"{s['file']}" + (f" p.{s['page']}" if s.get("page") else "") for s in msg["sources"]))

if prompt := st.chat_input("Ask about a policy, order 101, or a refund", disabled=st.session_state.pending):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Checking the demo support data..."):
            result = graph.invoke({"question": prompt}, config={"configurable": {"thread_id": st.session_state.thread_id}})
            state = graph.get_state({"configurable": {"thread_id": st.session_state.thread_id}})
            if state.next:
                st.session_state.pending = True
                st.session_state.pending_prompt = prompt
                st.rerun()
            answer = result.get("answer", "")
            st.markdown(answer)
            if result.get("sources"):
                st.caption("Sources: " + ", ".join(s["file"] + (f" p.{s['page']}" if s.get("page") else "") for s in result["sources"]))
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": result.get("sources", [])})

if st.session_state.pending:
    st.warning(f"Refund approval needed for: {st.session_state.pending_prompt}")
    left, right = st.columns(2)
    decision = True if left.button("Approve demo request", type="primary") else False if right.button("Reject request") else None
    if decision is not None:
        result = graph.invoke(Command(resume={"approved": decision}), config={"configurable": {"thread_id": st.session_state.thread_id}})
        st.session_state.messages.append({"role": "assistant", "content": result.get("answer", "")})
        st.session_state.pending = False
        st.rerun()

