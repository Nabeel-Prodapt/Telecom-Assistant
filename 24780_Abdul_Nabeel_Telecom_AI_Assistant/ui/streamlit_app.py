# ui/streamlit_app.py
import sys
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd

# allow imports from project root
ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR))

from orchestration.graph import create_graph  # workflow
from utils.database import run_query
from utils.document_loader import DocumentLoader

# docs directory for knowledge base
DOCS_DIR = ROOT_DIR / "data" / "documents"


# ---------------- Theming / Global Styles ----------------

PRIMARY_COLOR = "#0F766E"  # teal
ACCENT_COLOR = "#6366F1"   # indigo
BG_LIGHT = "#0B1120"       # dark background (matches Streamlit dark theme nicely)


def inject_global_css():
    """Inject custom CSS to make the app look more polished."""
    st.markdown(
        f"""
        <style>
        /* Global tweaks */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }}
        h1, h2, h3, h4 {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        /* Sidebar */
        [data-testid="stSidebar"] > div {{
            background: linear-gradient(180deg, #020617 0%, #02131F 40%, #020617 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.3);
        }}
        .sidebar-title {{
            font-size: 1.2rem;
            font-weight: 700;
            color: #E5E7EB;
            margin-bottom: 0.75rem;
        }}
        .sidebar-subtitle {{
            font-size: 0.9rem;
            color: #9CA3AF;
            margin-bottom: 0.75rem;
        }}

        /* "Cards" */
        .card {{
            border-radius: 0.8rem;
            padding: 1rem 1.2rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: linear-gradient(135deg, rgba(15,23,42,0.95), rgba(12,74,110,0.85));
            box-shadow: 0 14px 35px rgba(0,0,0,0.25);
            margin-bottom: 1rem;
        }}
        .card-soft {{
            border-radius: 0.75rem;
            padding: 0.8rem 1rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(15, 23, 42, 0.7);
            margin-bottom: 0.75rem;
        }}

        .card-header {{
            font-size: 0.95rem;
            font-weight: 600;
            color: #E5E7EB;
            margin-bottom: 0.4rem;
        }}
        .card-label {{
            font-size: 0.85rem;
            color: #9CA3AF;
        }}
        .card-value {{
            font-size: 0.9rem;
            color: #E5E7EB;
            font-weight: 500;
        }}

        /* Metrics */
        [data-testid="stMetric"] {{
            background: rgba(15, 23, 42, 0.8);
            border-radius: 0.8rem;
            padding: 0.75rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }}

        /* Tables */
        .stDataFrame, .stTable {{
            border-radius: 0.75rem;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(15,23,42,0.9);
        }}

        /* Chat message bubble tweaks */
        [data-testid="stChatMessage"] > div {{
            border-radius: 0.75rem !important;
        }}

        /* Main hero when logged out */
        .hero-title {{
            font-size: 2.1rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }}
        .hero-subtitle {{
            font-size: 0.95rem;
            color: #9CA3AF;
            max-width: 680px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------- Session Init ----------------

def init_session():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "user_type" not in st.session_state:
        st.session_state.user_type = None
    if "email" not in st.session_state:
        st.session_state.email = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "graph" not in st.session_state:
        st.session_state.graph = create_graph()
    if "customer_exists" not in st.session_state:
        st.session_state.customer_exists = None  # True/False/None
    if "customer_profile" not in st.session_state:
        st.session_state.customer_profile = None


# ---------------- Core Helpers ----------------

def run_query_through_graph(query: str) -> str:
    """Send a query through our LangGraph workflow."""
    state: dict = {
        "query": query,
        "customer_info": {"email": st.session_state.email},
        "classification": "",
        "intermediate_responses": {},
        "final_response": "",
        "chat_history": st.session_state.chat_history,
    }

    result = st.session_state.graph.invoke(state)
    return result["final_response"]


def _lookup_customer(email: str):
    """Check if a customer exists in DB for this email."""
    rows = run_query(
        "SELECT * FROM customers WHERE email = :email LIMIT 1",
        {"email": email},
    )
    if rows:
        return rows[0]
    return None


# ---------------- Sidebar (Login) ----------------

def sidebar_login():
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-title">📶 Telecom Service Assistant</div>',
            unsafe_allow_html=True,
        )

        if not st.session_state.authenticated:
            st.markdown(
                '<div class="sidebar-subtitle">Sign in as a customer or the telecom admin to continue.</div>',
                unsafe_allow_html=True,
            )

            with st.container():
                email = st.text_input("Email address")
                user_type = st.selectbox("User Type", ["Customer", "Admin"])

                if st.button("Login", type="primary", use_container_width=True):
                    if not email or "@" not in email:
                        st.error("Please enter a valid email.")
                        return

                    if user_type == "Customer":
                        customer = _lookup_customer(email)
                        if customer is None:
                            # Mark as not found, but still "logged in" so we can show message
                            st.session_state.authenticated = True
                            st.session_state.user_type = user_type
                            st.session_state.email = email
                            st.session_state.customer_exists = False
                            st.session_state.customer_profile = None
                            st.warning(
                                "We couldn't find a customer account for this email. "
                                "Customer features are disabled."
                            )
                            st.rerun()
                        else:
                            st.session_state.authenticated = True
                            st.session_state.user_type = user_type
                            st.session_state.email = email
                            st.session_state.customer_exists = True
                            st.session_state.customer_profile = customer
                            st.success(f"Logged in as Customer: {customer['name']}")
                            st.rerun()
                    else:
                        # ---- Secure Admin Login ----
                        allowed_admin = "telecomadmin@example.com"

                        if email.lower().strip() != allowed_admin:
                            st.error("Invalid admin credentials.")
                            return

                        st.session_state.authenticated = True
                        st.session_state.user_type = user_type
                        st.session_state.email = email
                        st.session_state.customer_exists = None
                        st.session_state.customer_profile = None
                        st.success("Logged in as Admin")
                        st.rerun()
        else:
            st.markdown(
                f"<div class='card-soft'><div class='card-header'>Session</div>"
                f"<div class='card-label'>Logged in as</div>"
                f"<div class='card-value'>{st.session_state.user_type}</div>"
                f"<div class='card-label' style='margin-top:0.25rem;'>Email</div>"
                f"<div class='card-value'>{st.session_state.email}</div></div>",
                unsafe_allow_html=True,
            )

            if st.session_state.user_type == "Customer":
                if st.session_state.customer_exists is False:
                    st.warning(
                        "No customer record found for this email. "
                        "Chat, account, and network features are disabled."
                    )
                elif (
                    st.session_state.customer_exists
                    and st.session_state.customer_profile is not None
                ):
                    c = st.session_state.customer_profile
                    st.caption(
                        f"Customer: {c['name']} (ID: {c['customer_id']})"
                    )

            if st.button("Logout", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.user_type = None
                st.session_state.email = None
                st.session_state.chat_history = []
                st.session_state.customer_exists = None
                st.session_state.customer_profile = None
                st.rerun()



# ---------------- Customer Views ----------------

def _load_customer_plan_and_usage(customer: dict):
    """Fetch current plan + latest usage from DB for this customer."""
    plan = None
    usage = None

    # Current plan from service_plans
    if customer.get("service_plan_id"):
        rows = run_query(
            "SELECT * FROM service_plans WHERE plan_id = :pid LIMIT 1",
            {"pid": customer["service_plan_id"]},
        )
        if rows:
            plan = rows[0]

    # Latest usage from customer_usage
    rows = run_query(
        """
        SELECT * FROM customer_usage
        WHERE customer_id = :cid
        ORDER BY billing_period_end DESC
        LIMIT 1
        """,
        {"cid": customer["customer_id"]},
    )
    if rows:
        usage = rows[0]

    return plan, usage


def _display_plan_metrics(plan: dict, usage: dict):
    """Show usage vs plan limits using real DB fields."""
    data_text = "No data"
    voice_text = "No data"
    sms_text = "No data"

    if plan and usage:
        data_used = float(usage.get("data_used_gb") or 0)
        voice_used = int(usage.get("voice_minutes_used") or 0)
        sms_used = int(usage.get("sms_count_used") or 0)

        # Data
        if plan["unlimited_data"]:
            data_text = f"{data_used} GB used (Unlimited)"
        else:
            data_limit = float(plan.get("data_limit_gb") or 0)
            remaining = max(0.0, data_limit - data_used)
            data_text = f"{data_used} GB used, {remaining:.2f} GB remaining"

        # Voice
        if plan["unlimited_voice"]:
            voice_text = f"{voice_used} mins used (Unlimited)"
        else:
            voice_limit = int(plan.get("voice_minutes") or 0)
            remaining = max(0, voice_limit - voice_used)
            voice_text = f"{voice_used} mins used, {remaining} mins remaining"

        # SMS
        if plan["unlimited_sms"]:
            sms_text = f"{sms_used} SMS used (Unlimited)"
        else:
            sms_limit = int(plan.get("sms_count") or 0)
            remaining = max(0, sms_limit - sms_used)
            sms_text = f"{sms_used} SMS used, {remaining} SMS remaining"

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Data Usage", data_text)
    with col2:
        st.metric("Voice Usage", voice_text)
    with col3:
        st.metric("SMS Usage", sms_text)


def customer_view():
    """
    Customer main view.

    If customer_exists == False → show 'not found' message and HIDE:
      - Chat Assistant
      - My Account
      - Network Status
    """
    if st.session_state.customer_exists is False:
        st.title("Telecom Service Assistant")
        st.error(
            "We couldn't find a customer account for this email.\n\n"
            "Please log out and use a registered email address, or contact support."
        )
        return

    st.markdown(
        f"<div class='hero-title'>Welcome to Telecom Service Assistant</div>"
        f"<div class='hero-subtitle'>Chat with an AI agent about your bills, "
        f"network issues, or find the best plan based on your real usage.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    tab1, tab2, tab3 = st.tabs(["💬 Chat Assistant", "📁 My Account", "🌐 Network Status"])

    # ---- Chat Assistant tab ----
    with tab1:
        st.header("Chat with our AI Assistant")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        if prompt := st.chat_input("How can I help you today?"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = run_query_through_graph(prompt)
                    st.write(response)

            st.session_state.chat_history.append(
                {"role": "assistant", "content": response}
            )

    # ---- My Account tab ----
    with tab2:
        st.header("My Account Information")

        customer = st.session_state.get("customer_profile")
        if not customer:
            st.info(
                "Customer profile not loaded. This may be a demo or incomplete configuration."
            )
        else:
            col_left, col_right = st.columns([1.3, 1])

            with col_left:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-header">Customer Details</div>', unsafe_allow_html=True)
                st.write(f"**Name:** {customer['name']}")
                st.write(f"**Customer ID:** `{customer['customer_id']}`")
                st.write(f"**Email:** {customer['email']}")
                st.write(f"**Phone:** {customer['phone_number']}")
                st.write(f"**Account Status:** {customer['account_status']}")
                st.write(
                    f"**Registration Date:** {customer.get('registration_date', 'N/A')}"
                )
                st.write(
                    f"**Last Billing Date:** {customer.get('last_billing_date', 'N/A')}"
                )
                st.markdown("</div>", unsafe_allow_html=True)

            plan, usage = _load_customer_plan_and_usage(customer)

            with col_right:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="card-header">Current Plan</div>', unsafe_allow_html=True)
                if plan:
                    st.write(f"**Plan Name:** {plan['name']} ({plan['plan_id']})")
                    st.write(f"**Monthly Cost:** ₹{plan['monthly_cost']}")
                    st.write(
                        "**Data Limit:** "
                        f"{'Unlimited' if plan['unlimited_data'] else str(plan['data_limit_gb']) + ' GB'}"
                    )
                    st.write(
                        "**Voice:** "
                        f"{'Unlimited' if plan['unlimited_voice'] else str(plan['voice_minutes']) + ' mins'}"
                    )
                    st.write(
                        "**SMS:** "
                        f"{'Unlimited' if plan['unlimited_sms'] else str(plan['sms_count']) + ' SMS'}"
                    )
                    st.write(f"**Description:** {plan.get('description', '')}")
                else:
                    st.info("No active plan found for this customer in the database.")
                st.markdown("</div>", unsafe_allow_html=True)

            st.subheader("Recent Usage")
            if usage:
                st.write(
                    f"**Billing Period:** {usage['billing_period_start']} → {usage['billing_period_end']}"
                )
                _display_plan_metrics(plan, usage)
            else:
                st.info("No recent usage record found for this customer.")

    # ---- Network Status tab ----
    with tab3:
        st.header("Network Status (from DB if available)")

        try:
            incidents = run_query(
                "SELECT * FROM network_incidents ORDER BY start_time DESC LIMIT 10"
            )
            if incidents:
                st.subheader("Recent Network Incidents")
                st.dataframe(pd.DataFrame(incidents), width="stretch")
            else:
                st.info("No recent network incidents recorded in the database.")
        except Exception:
            st.info("Network incident data is not available. Showing demo data instead.")
            demo_df = pd.DataFrame(
                {
                    "Region": ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad"],
                    "4G Status": ["Normal", "Normal", "Degraded", "Normal", "Normal"],
                    "5G Status": ["Normal", "Maintenance", "Normal", "Normal", "Degraded"],
                }
            )
            st.dataframe(demo_df, width="stretch")


# ---------------- Admin View ----------------

def _list_knowledge_docs():
    """List files currently in data/documents for admin view."""
    docs_info = []
    if DOCS_DIR.exists():
        for p in DOCS_DIR.iterdir():
            if p.is_file():
                docs_info.append(
                    {
                        "File Name": p.name,
                        "Type": p.suffix.lstrip(".").upper() or "N/A",
                        "Size (KB)": round(p.stat().st_size / 1024, 1),
                        "Last Modified": datetime.fromtimestamp(
                            p.stat().st_mtime
                        ).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
    return docs_info


def admin_view():
    st.markdown(
        "<div class='hero-title'>Admin Dashboard</div>"
        "<div class='hero-subtitle'>Manage the telecom knowledge base, "
        "monitor customer tickets, and keep an eye on network health.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    tab1, tab2, tab3 = st.tabs(
        ["📚 Knowledge Base Management", "🎧 Customer Support", "🌐 Network Monitoring"]
    )

    # ---- Knowledge base tab ----
    with tab1:
        st.header("Knowledge Base Management")
        st.markdown(
            "Upload or review documents that power the AI assistant for how-to and FAQ answers."
        )

        uploaded_files = st.file_uploader(
            "Upload PDF, Markdown, or Text files",
            type=["pdf", "md", "txt"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            loader = DocumentLoader(uploaded_files)
            result = loader.upload_files()
            if result["status"] == "success":
                st.success(result["message"])
            else:
                st.error(result["message"])

        st.subheader("Existing Documents")
        docs_info = _list_knowledge_docs()
        if docs_info:
            docs_df = pd.DataFrame(docs_info)
            st.dataframe(docs_df, width="stretch")
        else:
            st.info(
                "No documents found in the knowledge base folder yet. "
                "Upload some files above to populate the knowledge base."
            )

    # ---- Customer Support tab ----
    with tab2:
        st.header("Customer Support Dashboard")

        try:
            tickets = run_query(
                """
                SELECT st.*, c.name AS customer_name
                FROM support_tickets st
                LEFT JOIN customers c ON st.customer_id = c.customer_id
                ORDER BY creation_time DESC
                """
            )
            if tickets:
                tickets_df = pd.DataFrame(tickets)

                total_tickets = len(tickets_df)
                resolved = (tickets_df["status"] == "Resolved").sum()
                open_tickets = total_tickets - resolved

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Tickets", total_tickets)
                with col2:
                    st.metric("Open / In-Progress", open_tickets)
                with col3:
                    st.metric("Resolved", resolved)

                st.subheader("Recent Support Tickets")
                st.dataframe(tickets_df, width="stretch")
            else:
                st.info("No support tickets found in the database.")
        except Exception as e:
            st.error(f"Unable to load support tickets from database: {e}")

    # ---- Network monitoring tab ----
    with tab3:
        st.header("Network Monitoring")

        try:
            incidents = run_query(
                "SELECT * FROM network_incidents ORDER BY start_time DESC LIMIT 20"
            )
            if incidents:
                incidents_df = pd.DataFrame(incidents)

                total_incidents = len(incidents_df)
                active = (incidents_df["status"] != "Resolved").sum()
                critical = (incidents_df["severity"] == "Critical").sum()

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Incidents (recent)", total_incidents)
                with col2:
                    st.metric("Active Incidents", active)
                with col3:
                    st.metric("Critical Incidents", critical)

                st.subheader("Recent Network Incidents")
                st.dataframe(incidents_df, width="stretch")
            else:
                st.info("No network incidents found in the database.")
        except Exception as e:
            st.error(f"Unable to load network incidents from database: {e}")


# ---------------- Main ----------------

def main():
    st.set_page_config(
        page_title="Telecom Service Assistant",
        page_icon="📶",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_global_css()
    init_session()
    sidebar_login()

    if st.session_state.authenticated:
        if st.session_state.user_type == "Customer":
            customer_view()
        else:
            admin_view()
    else:
        # Logged out landing hero
        st.markdown(
            f"<div class='hero-title'>📶 Telecom Service Assistant</div>"
            f"<div class='hero-subtitle'>A unified AI assistant for billing, "
            f"network diagnostics, and plan optimization – powered by your "
            f"telecom data and knowledge base.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        col1, col2 = st.columns([1.5, 1])
        with col1:
            st.markdown(
                '<div class="card">'
                "<div class='card-header'>What you can do here</div>"
                "<ul>"
                "<li>Ask billing questions like <em>“Why is my bill higher this month?”</em></li>"
                "<li>Diagnose network issues such as slow internet or call drops</li>"
                "<li>Get personalized plan recommendations based on your usage</li>"
                "<li>For admins: upload docs and monitor tickets & network health</li>"
                "</ul>"
                "</div>",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                '<div class="card-soft">'
                "<div class='card-header'>Get started</div>"
                "<div class='card-label'>Use the left sidebar to log in as a customer or the admin user.</div>"
                "</div>",
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
