# orchestrator.py
from agents import (
    document_loader_agent,
    qa_agent,
    extraction_agent,
    summarization_agent,
    report_agent
)

def orchestrator(user_input, dataset_dir, intent="qa", **kwargs):
    """
    Routes request to the correct specialized agent.
    intent = ["load", "qa", "extract", "summarize", "report"]
    """
    if intent == "load":
        return document_loader_agent(dataset_dir)
    elif intent == "qa":
        return qa_agent(user_input, **kwargs)
    elif intent == "extract":
        return extraction_agent(user_input, **kwargs)
    elif intent == "summarize":
        return summarization_agent(user_input, **kwargs)
    elif intent == "report":
        return report_agent(dataset_dir)
    else:
        return {"error": "Unknown intent"}
