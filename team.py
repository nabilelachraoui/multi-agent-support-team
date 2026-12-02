"""A small team of agents that handles a support question together.

The team has four members:
  - supervisor: reads the state and hands the work to the right
    specialist. Plain routing, no guessing, so it never misroutes.
  - triage: works out what kind of problem it is (VPN, printer,
    password, wifi, other) and how urgent it is.
  - research: searches the tickets and knowledge base articles.
  - response: writes the final answer using only what research
    found, and says which ticket or article it came from.

Flow: supervisor -> triage -> supervisor -> research -> supervisor
-> response. If research finds nothing, the supervisor sends it
back once with a broader query. If it still finds nothing, the
response agent says so plainly instead of guessing.

Usage:
    python build_index.py   (once, before the first run)
    python team.py "How do I fix the VPN connection?"
"""

import re
import sys

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages

from tools import search_support, search_support_tool

CATEGORIES = ["VPN", "printer", "password", "wifi", "other"]


class TeamState(TypedDict):
    messages: Annotated[list, add_messages]
    category: str
    urgency: str
    findings: str
    research_tries: int
    next: str


def make_model():
    # Temperature 0 keeps the answers steady, so the agents call
    # their tools instead of guessing.
    return ChatOllama(model="llama3.1", temperature=0)


def build_team(model=None, search=None):
    model = model or make_model()
    search = search or search_support

    triage_agent = create_agent(
        model=model,
        tools=[],
        system_prompt=(
            "You are the triage agent. Read the support question and "
            "classify it. Reply with exactly two lines, nothing else:\n"
            "Category: one of VPN, printer, password, wifi, other\n"
            "Urgency: one of low, medium, high"
        ),
    )

    research_agent = create_agent(
        model=model,
        tools=[search_support_tool],
        system_prompt=(
            "You are the research agent. Always call the "
            "search_support_tool before answering, with no other text "
            "first. Only use what the tool returns."
        ),
    )

    response_agent = create_agent(
        model=model,
        tools=[],
        system_prompt=(
            "You are the response writer. Answer the question using "
            "only the research notes in the message. Say which ticket "
            "ID or article name the answer came from, using only the "
            "sources in the notes. If the notes say nothing useful, "
            "say so plainly and do not guess."
        ),
    )

    def supervisor(state: TeamState):
        # The supervisor is a simple router. It reads what the team
        # has done so far and picks the next specialist.
        if not state.get("category"):
            return {"next": "triage"}
        if not state.get("findings"):
            return {"next": "research"}
        if state["findings"].startswith("No matching") and state.get("research_tries", 0) < 2:
            return {"next": "research"}
        return {"next": "respond"}

    def triage(state: TeamState):
        question = state["messages"][-1].content
        result = triage_agent.invoke({"messages": [HumanMessage(content=question)]})
        text = result["messages"][-1].content
        category, urgency = parse_triage(text)
        return {
            "category": category,
            "urgency": urgency,
            "messages": [HumanMessage(content=f"Triage: {category}, {urgency} urgency.")],
        }

    def research(state: TeamState):
        question = state["messages"][0].content
        tries = state.get("research_tries", 0)
        # First try uses the full question. A retry uses just the
        # category, which is a broader search.
        query = question if tries == 0 else state.get("category", question)
        result = research_agent.invoke({"messages": [HumanMessage(content=query)]})
        findings = ""
        for msg in result["messages"]:
            if msg.type == "tool":
                findings += msg.content + "\n\n"
        if not findings.strip():
            # The model did not call the tool, so search directly.
            # The answer still only comes from the search results.
            findings = search(query)
        return {"findings": findings.strip(), "research_tries": tries + 1}

    def respond(state: TeamState):
        question = state["messages"][0].content
        notes = state.get("findings", "No matching tickets or articles found.")
        message = (
            f"Question: {question}\n\n"
            f"Here is what research found:\n{notes}\n\n"
            "Answer the question using only the research above."
        )
        result = response_agent.invoke({"messages": [HumanMessage(content=message)]})
        return {"messages": [result["messages"][-1]]}

    graph = StateGraph(TeamState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("triage", triage)
    graph.add_node("research", research)
    graph.add_node("respond", respond)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {"triage": "triage", "research": "research", "respond": "respond", "end": END},
    )
    graph.add_edge("triage", "supervisor")
    graph.add_edge("research", "supervisor")
    graph.add_edge("respond", END)
    return graph.compile()


def parse_triage(text: str):
    category, urgency = "other", "medium"
    cat = re.search(r"Category:\s*(\w+)", text, re.IGNORECASE)
    if cat:
        # Match against the known list so the casing stays consistent.
        for known in CATEGORIES:
            if cat.group(1).lower() == known.lower():
                category = known
                break
    urg = re.search(r"Urgency:\s*(\w+)", text, re.IGNORECASE)
    if urg and urg.group(1).lower() in ["low", "medium", "high"]:
        urgency = urg.group(1).lower()
    return category, urgency


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else "How do I fix the VPN connection?"
    team = build_team()
    result = team.invoke(
        {
            "messages": [HumanMessage(content=question)],
            "category": "",
            "urgency": "",
            "findings": "",
            "research_tries": 0,
            "next": "",
        }
    )
    print(f"Triage: {result['category']}, {result['urgency']} urgency.")
    print()
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
