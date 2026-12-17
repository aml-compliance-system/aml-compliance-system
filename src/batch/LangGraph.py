from __future__ import annotations

from langgraph.graph import END, StateGraph

from .AMLPipelineState import AMLPipelineState
from .nodes import (
    customer_deviation_node,
    evaluation_node,
    graph_context_node,
    llm_api_node,
    meta_learner_node,
    preprocessing_node,
    risk_agent_node,
    run_anomaly_model,
    run_behavioral_model,
    run_xgboost_model,
)


def build_aml_pipeline():
    """Run four detection branches before the sequential scoring and reporting stages."""
    workflow = StateGraph(AMLPipelineState)

    workflow.add_node("preprocessing", preprocessing_node)
    workflow.add_node("customer_deviation", customer_deviation_node)
    workflow.set_entry_point("preprocessing")
    workflow.add_edge("preprocessing", "customer_deviation")

    parallel_branches = {
        "xgboost": run_xgboost_model,
        "anomaly": run_anomaly_model,
        "behavioral": run_behavioral_model,
        "graph_context": graph_context_node,
    }
    for name, run_branch in parallel_branches.items():
        workflow.add_node(name, run_branch)
        workflow.add_edge("customer_deviation", name)

    workflow.add_node("meta_learner", meta_learner_node)
    # A single list edge makes LangGraph wait for every branch to finish.
    workflow.add_edge(list(parallel_branches), "meta_learner")

    workflow.add_node("risk_agent", risk_agent_node)
    workflow.add_node("llm_api", llm_api_node)
    workflow.add_node("evaluation", evaluation_node)
    workflow.add_edge("meta_learner", "risk_agent")
    workflow.add_edge("risk_agent", "llm_api")
    workflow.add_edge("llm_api", "evaluation")
    workflow.add_edge("evaluation", END)

    return workflow.compile()

app = build_aml_pipeline()