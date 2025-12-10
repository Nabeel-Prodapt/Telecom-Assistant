# agents/billing_agents.py
from __future__ import annotations

from typing import Optional, Dict, Any

from crewai import Agent, Task, Crew, Process, LLM

from utils.database import run_query, get_tables
from config.config import get_openai_api_key, get_openai_model


# ---------------------------------------------------------
# Low-level DB helpers (safe for SQLite)
# ---------------------------------------------------------

def _load_customer_by_identifier(identifier: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Resolve a customer either by email (contains '@') or by numeric ID.
    Uses our own SQLite-safe queries (no information_schema).
    """
    if not identifier:
        return None

    tables = get_tables()
    if "customers" not in tables:
        return None

    if "@" in str(identifier):
        rows = run_query(
            "SELECT * FROM customers WHERE email = :email LIMIT 1",
            {"email": identifier},
        )
    else:
        # treat as customer_id
        rows = run_query(
            "SELECT * FROM customers WHERE customer_id = :cid LIMIT 1",
            {"cid": identifier},
        )

    if rows:
        return rows[0]
    return None


def _load_current_plan(customer: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Load the customer's current plan from service_plans, if present.
    """
    tables = get_tables()
    if "service_plans" not in tables:
        return None

    plan_id = customer.get("service_plan_id")
    if not plan_id:
        return None

    rows = run_query(
        "SELECT * FROM service_plans WHERE plan_id = :pid LIMIT 1",
        {"pid": plan_id},
    )
    if rows:
        return rows[0]
    return None


def _load_latest_usage(customer: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Load the most recent row from customer_usage for this customer.
    """
    tables = get_tables()
    if "customer_usage" not in tables:
        return None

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
        return rows[0]
    return None


def _build_billing_context(
    customer: Dict[str, Any],
    plan: Optional[Dict[str, Any]],
    usage: Optional[Dict[str, Any]],
) -> str:
    """
    Build a structured text block with all billing info
    that the CrewAI agents will use as context.
    """
    name = customer.get("name", "Customer")

    lines = [f"Customer Name: {name}"]
    lines.append(f"Customer ID: {customer.get('customer_id')}")
    lines.append(f"Email: {customer.get('email')}")
    lines.append(f"Account Status: {customer.get('account_status')}")

    if plan:
        lines.append("\n[PLAN]")
        lines.append(f"Plan ID: {plan['plan_id']}")
        lines.append(f"Plan Name: {plan['name']}")
        lines.append(f"Monthly Cost (INR): {plan['monthly_cost']}")
        lines.append(
            "Data: "
            + (
                "Unlimited"
                if plan["unlimited_data"]
                else f"{plan.get('data_limit_gb')} GB"
            )
        )
        lines.append(
            "Voice: "
            + (
                "Unlimited"
                if plan["unlimited_voice"]
                else f"{plan.get('voice_minutes')} minutes"
            )
        )
        lines.append(
            "SMS: "
            + (
                "Unlimited"
                if plan["unlimited_sms"]
                else f"{plan.get('sms_count')} SMS"
            )
        )
    else:
        lines.append("\n[PLAN]")
        lines.append("No active plan record found for this customer.")

    if usage:
        lines.append("\n[USAGE/LATEST BILL]")
        lines.append(
            f"Billing Period: {usage.get('billing_period_start')} → "
            f"{usage.get('billing_period_end')}"
        )
        lines.append(f"Data Used (GB): {usage.get('data_used_gb')}")
        lines.append(f"Voice Minutes Used: {usage.get('voice_minutes_used')}")
        lines.append(f"SMS Used: {usage.get('sms_count_used')}")
        lines.append(
            f"Additional Charges (INR): {usage.get('additional_charges', 0)}"
        )
        lines.append(
            f"Total Bill Amount (INR): {usage.get('total_bill_amount', 0)}"
        )
    else:
        lines.append("\n[USAGE/LATEST BILL]")
        lines.append("No recent usage/billing record found for this customer.")

    return "\n".join(lines)


# ---------------------------------------------------------
# LLM builder for CrewAI
# ---------------------------------------------------------

def _build_llm() -> LLM:
    api_key = get_openai_api_key()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing in .env")

    model = get_openai_model() or "gpt-4o-mini"

    return LLM(
        model=model,
        api_key=api_key,
        temperature=0.1,
    )


# ---------------------------------------------------------
# Main entry point used by LangGraph crew_ai_node
# ---------------------------------------------------------

def process_billing_query(
    customer_identifier: Optional[str],
    query: str,
) -> str:
    """
    Main entry point used by the LangGraph `crew_ai_node`.

    Design (matches your 1.4.2 section, but WITHOUT NL2SQLTool):

    1. Look up the customer, plan, and latest usage directly via Python/SQLite.
    2. Build a `billing_context` string summarizing all DB facts.
    3. Create a CrewAI 'Billing Specialist' agent and 'Service Advisor' agent.
    4. Task 1 (Billing Specialist):
       - Use billing_context + user query to explain the bill and charges.
    5. Task 2 (Service Advisor):
       - Use billing_context + Task 1 output to suggest add-ons / plan changes
         and give a friendly final explanation.
    6. Crew runs sequentially; the final answer is returned.
    """

    if not customer_identifier:
        return (
            "I couldn't identify your account from this session.\n"
            "Please make sure you are logged in with a valid customer email."
        )

    # 1) Get DB facts (safe for SQLite)
    customer = _load_customer_by_identifier(customer_identifier)
    if not customer:
        return (
            "I couldn't find a customer account linked to this identifier.\n"
            "Please check that you're using the same email registered with the service."
        )

    plan = _load_current_plan(customer)
    usage = _load_latest_usage(customer)
    billing_context = _build_billing_context(customer, plan, usage)

    # 2) Build LLM and agents (no SQL tools → no information_schema bug)
    llm = _build_llm()

    billing_specialist = Agent(
        role="Billing Specialist",
        goal=(
            "Analyze telecom customer bills, break down charges clearly, and "
            "explain why the bill has a particular amount (including overage "
            "and add-ons) using the provided billing context."
        ),
        backstory=(
            "You are an expert telecom billing analyst who understands plans, "
            "usage, overage rules, taxes and add-on packs. You ALWAYS rely on "
            "the given billing context, which comes from the official database."
        ),
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )

    service_advisor = Agent(
        role="Service Advisor",
        goal=(
            "Based on the billing analysis and the customer's usage, "
            "recommend suitable plans or add-on packs that improve value "
            "or reduce bill shock. Explain options in simple language."
        ),
        backstory=(
            "You are a friendly telecom service advisor who helps customers "
            "optimize their plans. You understand plan features and typical "
            "add-on packs and use the billing analysis and context as input."
        ),
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )

    # 3) Define tasks (tuned to produce conversational answers, no heavy headings)
    billing_task = Task(
        description=(
            "You are a Telecom Billing Specialist.\n\n"
            f"User query:\n\"{query}\"\n\n"
            "You are given the following billing context extracted directly "
            "from the telecom billing database:\n\n"
            f"{billing_context}\n\n"
            "Using ONLY this context (do not invent new data), explain the "
            "customer's latest bill in a clear, friendly way:\n"
            "- Mention the base plan and billing period.\n"
            "- Compare actual usage vs what the plan includes.\n"
            "- Mention any extra charges or confirm there are none.\n"
            "- Explain in simple terms why the final bill amount is what it is.\n\n"
            "Write in natural, conversational language. Do NOT use headings like "
            "'Summary', 'Breakdown', or 'Conclusion'. You can use a few short "
            "bullets if it helps clarity, but keep the structure simple."
        ),
        expected_output=(
            "A natural explanation of the customer's bill, in plain language, "
            "ready to show to the customer."
        ),
        agent=billing_specialist,
    )

    advisor_task = Task(
        description=(
            "You are a Telecom Service Advisor.\n\n"
            f"The customer asked:\n\"{query}\"\n\n"
            "You have access to:\n"
            "1) The Billing Specialist's analysis (context from previous task).\n"
            "2) The same billing context from the database:\n\n"
            f"{billing_context}\n\n"
            "Based on that, you must:\n"
            "1. Briefly highlight the key reasons for the bill in 2–3 short points.\n"
            "2. If the user asked 'why is my bill high', clearly state the main reasons "
            "(for example, high data usage, extra calls, or just the fixed plan rental).\n"
            "3. If the user asked about 'add-on packs' or 'how to reduce the bill', "
            "suggest 1–3 simple options (like higher data plan, extra data pack, or "
            "downgrading) and relate them to their actual usage.\n"
            "4. Keep the tone polite, concise, and reassuring.\n\n"
            "Important style rules:\n"
            "- Do NOT include headings like 'Summary', 'Reasoning', or 'Conclusion'.\n"
            "- Write as if you are chatting directly with the customer.\n"
            "- You may use a few bullets, but keep things short and easy to read.\n\n"
            "Return a final answer ready to be shown to the customer."
        ),
        expected_output=(
            "A friendly, customer-ready explanation that directly answers the "
            "user's billing question and, when relevant, suggests ways to avoid "
            "bill shock in future."
        ),
        agent=service_advisor,
        context=[billing_task],
    )

    # 4) Run the crew sequentially: Billing Specialist → Service Advisor
    crew = Crew(
        agents=[billing_specialist, service_advisor],
        tasks=[billing_task, advisor_task],
        process=Process.sequential,
        verbose=True,
    )

    try:
        result = crew.kickoff()
        return str(result)
    except Exception as e:
        return (
            "Sorry, I ran into a problem while analyzing your billing question.\n\n"
            f"Technical details: {type(e).__name__}: {e}"
        )
