# agents/service_agents.py
from __future__ import annotations

from typing import Optional, Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from utils.database import run_query, get_tables
from config.config import get_openai_api_key, get_openai_model


# ---------------------------------------------------------
# Helpers to load customer profile
# ---------------------------------------------------------

def _load_customer_profile(customer_email: Optional[str]) -> Dict[str, Any]:
    """
    Load customer record, current plan, last billing-period usage,
    and all available plans from the DB.
    """

    profile: Dict[str, Any] = {
        "customer": None,
        "current_plan": None,
        "usage": None,
        "plans": None,
    }

    # Load all plans
    tables = get_tables()
    if "service_plans" in tables:
        profile["plans"] = run_query("SELECT * FROM service_plans")

    if not customer_email:
        return profile

    # Load customer details
    rows = run_query(
        "SELECT * FROM customers WHERE email = :email LIMIT 1",
        {"email": customer_email},
    )
    if not rows:
        return profile

    customer = rows[0]
    profile["customer"] = customer

    # Load current plan
    if customer.get("service_plan_id") and profile["plans"]:
        plan_id = customer["service_plan_id"]
        for p in profile["plans"]:
            if p["plan_id"] == plan_id:
                profile["current_plan"] = p
                break

    # Load latest usage (correct columns + ordering)
    if "customer_usage" in tables:
        usage_rows = run_query(
            """
            SELECT * FROM customer_usage
            WHERE customer_id = :cid
            ORDER BY billing_period_end DESC
            LIMIT 1
            """,
            {"cid": customer["customer_id"]},
        )
        if usage_rows:
            profile["usage"] = usage_rows[0]

    return profile


# ---------------------------------------------------------
# Format plan for display
# ---------------------------------------------------------

def _format_plan(p: dict) -> str:
    data = "Unlimited" if p["unlimited_data"] else f"{p['data_limit_gb']}GB"
    voice = "Unlimited" if p["unlimited_voice"] else f"{p['voice_minutes']} min"
    sms = "Unlimited" if p["unlimited_sms"] else f"{p['sms_count']} SMS"

    return (
        f"- {p['name']} ({p['plan_id']}): ₹{p['monthly_cost']} / month | "
        f"{data} | {voice} | {sms}"
    )


# ---------------------------------------------------------
# LangChain LLM builder
# ---------------------------------------------------------

def _build_llm() -> ChatOpenAI:
    key = get_openai_api_key()
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY in .env")

    return ChatOpenAI(
        model=get_openai_model(),
        temperature=0.2,
        openai_api_key=key,
    )


# ---------------------------------------------------------
# Personalized Plan Recommendation (Version C) - conversational
# ---------------------------------------------------------

def recommend_personalized_plan(customer_email: Optional[str], user_query: str) -> str:
    """
    Personalized plan suggestion using:
    - customer profile
    - real usage (from customer_usage)
    - current plan features
    - all available service_plans

    Output style: simple, conversational answer (no heavy headings).
    """

    profile = _load_customer_profile(customer_email)

    plans: List[dict] = profile.get("plans", []) or []
    current_plan = profile.get("current_plan")
    usage = profile.get("usage")
    customer = profile.get("customer")

    # Format plans
    plan_text = "\n".join(_format_plan(p) for p in plans) if plans else "(No plans)"

    # Format customer profile
    if customer and current_plan:
        customer_text = (
            f"Customer ID: {customer['customer_id']}\n"
            f"Name: {customer['name']}\n"
            f"Current Plan: {current_plan['name']} ({current_plan['plan_id']})\n"
            f"Monthly Cost: ₹{current_plan['monthly_cost']}\n"
        )
    else:
        customer_text = "No customer profile available.\n"

    # Format usage (using correct column names)
    if usage:
        customer_usage_text = (
            f"Billing Period: {usage['billing_period_start']} → {usage['billing_period_end']}\n"
            f"Last Billing Period Usage:\n"
            f"- Data: {usage['data_used_gb']} GB\n"
            f"- Voice: {usage['voice_minutes_used']} min\n"
            f"- SMS: {usage['sms_count_used']}\n"
            f"- Total Bill Amount: ₹{usage['total_bill_amount']}\n"
        )
    else:
        customer_usage_text = "No usage data available.\n"

    llm = _build_llm()

    # Prompt (conversational, no "Summary/Reasoning/Conclusion" headings)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a friendly telecom plan assistant for an Indian operator.

Use the customer's real profile, their current plan, and their recent usage
to recommend the best plan or add-on options.

Your goals:
- Understand what the user is asking (cheaper bill, more data, roaming, family sharing, etc.).
- Compare their current plan with their actual usage.
- Decide whether they should stay, upgrade, downgrade, or add an add-on pack.
- Mention 1–3 concrete options (plan names / add-ons) with simple reasoning.

Style rules:
- Answer in natural, conversational language.
- Do NOT use headings like "Summary", "Recommended Plans", "Reasoning", or "Conclusion".
- You can use short bullet points if helpful, but keep the answer compact and easy to read.
- Talk directly to the customer, e.g. "Based on your usage, I'd suggest…".
"""
            ),
            (
                "user",
                """
Here is the context:

User query:
{query}

Customer profile:
{customer_profile}

Recent usage:
{usage}

Available plans:
{plans}

Based on all of this, give the best recommendation in a simple conversational style.
If the user explicitly asks about add-on packs, clearly mention suitable add-ons
for their current plan, and say when upgrading the base plan would be better.
"""
            ),
        ]
    )

    messages = prompt.format_messages(
        query=user_query,
        customer_profile=customer_text,
        usage=customer_usage_text,
        plans=plan_text,
    )

    response = llm.invoke(messages)
    return response.content
