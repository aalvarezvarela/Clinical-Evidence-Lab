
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

            # Wrap in a form so pressing Enter triggers submission
            with st.form("login_form", clear_on_submit=False):
                pwd = st.text_input("Enter password to access the app:", type="password")
                submitted = st.form_submit_button("Login")

            # Login logic runs if either Login button clicked or Enter pressed
            if submitted:
                if pwd == PASSWORD_APP:
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")

            st.stop()