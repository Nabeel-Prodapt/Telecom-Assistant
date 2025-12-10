# agents/network_agents.py
from __future__ import annotations

from typing import Optional
from openai import OpenAI

from config.config import get_openai_api_key, get_openai_model


def _build_client() -> OpenAI:
    key = get_openai_api_key()
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY in your environment or .env")
    return OpenAI(api_key=key)


def _diagnostics_agent(query: str, customer_id: Optional[str]) -> str:
    """
    Internal-only agent.

    Produces a technical diagnostics summary for the reported issue.
    This text is NOT shown directly to the user; it is only passed
    to the resolution agent.
    """
    client = _build_client()

    system_prompt = """
You are a Telecom Network Diagnostics Specialist.
Analyze network issues including:
- slow internet
- no signal
- call drops
- VoLTE not working
- 5G issues
- SIM/network registration failures

Your output is for INTERNAL USE ONLY (engineering / support staff), not for customers.

Produce:
- The most likely root causes
- Whether it seems device-related, SIM-related, or network-area-related
- What parameters should be checked (RSSI/RSRP, SINR, APN, VoLTE toggle, network mode, etc.)
- A short technical summary

Keep it structured but concise. No need to be polite; this is an internal note.
"""

    message = (
        f"Customer identifier: {customer_id}\n"
        f"Reported issue: {query}\n"
        "Generate your technical diagnostic analysis:"
    )

    response = client.chat.completions.create(
        model=get_openai_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content


def _resolution_agent(diagnostics_summary: str, user_query: str) -> str:
    """
    Customer-facing agent.

    Takes the internal diagnostics and converts them into a clear
    explanation and step-by-step guidance for the user.
    """
    client = _build_client()

    system_prompt = """
You are a Telecom Network Resolution Specialist.

Your job is to take INTERNAL technical diagnostics and convert them into
a clear, friendly explanation for the customer.

Output style:
- Start with 1–2 short sentences explaining what is most likely happening.
- Then give 3–6 numbered steps the customer can follow to troubleshoot.
- Optionally end with 1 short tip on how to avoid the issue in future.
- DO NOT show any internal headings like "Network Diagnostics" etc.
- DO NOT mention that there was an internal diagnostics step.
- DO NOT be overly technical (avoid acronyms unless necessary, and explain them simply).

Write as if you are chatting with the customer on support.
"""

    user_msg = (
        "Here is the internal technical diagnostics summary from engineering:\n\n"
        f"{diagnostics_summary}\n\n"
        "The customer originally asked:\n"
        f"\"{user_query}\"\n\n"
        "Now write a clear, customer-facing response that follows the style rules."
    )

    response = client.chat.completions.create(
        model=get_openai_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.4,
    )

    return response.choices[0].message.content


def process_network_query(query: str, customer_identifier: Optional[str] = None) -> str:
    """
    High-level method used by LangGraph node.

    Flow:
        1. Diagnostics Agent (internal, technical)
        2. Resolution Agent (customer-facing)

    Only the final resolution text is returned to the UI.
    """

    try:
        diagnostics = _diagnostics_agent(query, customer_identifier)
        resolution = _resolution_agent(diagnostics, query)

        # ❗ Return ONLY the customer-facing answer.
        return resolution

    except Exception as e:
        return (
            "Sorry, I ran into a problem while diagnosing your network issue.\n\n"
            f"Technical details: {type(e).__name__}: {e}"
        )
