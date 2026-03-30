from operator import add
from typing_extensions import TypedDict
from typing import List, Optional, Annotated
from langgraph.graph import StateGraph, START, END

class Log(TypedDict):
    id: str
    question: str
    docs: Optional[List]
    answer: str
    grade: Optional[int]
    grader: Optional[str]
    feedback: Optional[str]

class FailureAnalysisState(TypedDict):
    cleaned_logs: List[Log]
    failures: List[Log]
    fa_summary: str
    processed_logs: List[str]

class FailureAnalysisOutputState(TypedDict):
    fa_summary: str
    processed_logs: List[str]


def get_failures(state):
    cleaned_logs = state["cleaned_logs"]
    failures = [
        log for log in cleaned_logs
        if isinstance(log, dict) and (log.get("grade") or 0) < 3
    ]
    return {"failures": failures}


def fa_generate_summary(state):
    failures = state["failures"]
    fa_summary = "Poor quality retrieval of Chroma documentation."
    return {
        "fa_summary": fa_summary,
        "processed_logs": [
            f"failure-analysis-on-log-{failure["id"]}" for failure in failures
        ],
    }


fa_builder = StateGraph(
    state_schema=FailureAnalysisState,
    output_schema=FailureAnalysisOutputState
)

fa_builder.add_node("get_failures", get_failures)
fa_builder.add_node("generate_summary", fa_generate_summary)

fa_builder.add_edge(START, "get_failures")
fa_builder.add_edge("get_failures", "generate_summary")
fa_builder.add_edge("generate_summary", END)

fa_graph = fa_builder.compile()


class QuestionSummarizationState(TypedDict):
    cleaned_logs: List[Log]
    qs_summary: str
    report: str
    processed_logs: List[str]

class QuestionSummarizationOutputState(TypedDict):
    report: str
    processed_logs: List[str]


def qs_generate_summary(state):
    cleaned_logs = state["cleaned_logs"]

    summary = "Questions focused on usage of ChatOllama and Chroma vector store."

    return {
        "qs_summary": summary,
        "processed_logs": [
            f"summary-on-log-{log["id"]}" for log in cleaned_logs
        ],
    }


def send_to_slack(state):
    qs_summary = state["qs_summary"]
    report = f"REPORT: {qs_summary}"
    return {"report": report}


qs_builder = StateGraph(
    QuestionSummarizationState,
    output_schema=QuestionSummarizationOutputState
)

qs_builder.add_node("generate_summary", qs_generate_summary)
qs_builder.add_node("send_to_slack", send_to_slack)

qs_builder.add_edge(START, "generate_summary")
qs_builder.add_edge("generate_summary", "send_to_slack")
qs_builder.add_edge("send_to_slack", END)

qs_graph = qs_builder.compile()

class EntryGraphState(TypedDict):
    raw_logs: List[Log]

    cleaned_logs: Optional[List[Log]]
    fa_summary: Optional[str]
    report: Optional[str]

    processed_logs: Annotated[List[str], add]


def clean_logs(state):
    raw_logs = state["raw_logs"]
    cleaned_logs = raw_logs  # simple pass-through
    return {"cleaned_logs": cleaned_logs}


entry_builder = StateGraph(EntryGraphState)

entry_builder.add_node("clean_logs", clean_logs)
entry_builder.add_node("failure_analysis", fa_graph)
entry_builder.add_node("question_summarization", qs_graph)

entry_builder.add_edge(START, "clean_logs")
entry_builder.add_edge("clean_logs", "failure_analysis")
entry_builder.add_edge("clean_logs", "question_summarization")

entry_builder.add_edge("failure_analysis", END)
entry_builder.add_edge("question_summarization", END)

graph = entry_builder.compile()

