
import dotenv
import streamlit as st
from dotenv import load_dotenv
import os
load_dotenv()
PASSWORD_APP = os.getenv("PASSWORD_APP")

# --- Password logic ---
def password_gate(title = "Demo"):
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title(f"🔐 {title} Login")
        pwd = st.text_input("Enter password to access the app:", type="password")
        if st.button("Login"):
            if pwd == PASSWORD_APP:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        st.stop()
