from langchain_ollama import ChatOllama

from app.agents.state import AgentState


# ARQON SPECTRA - Dataset Analyst Agent

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


def dataset_analyst_agent(
    state: AgentState
) -> dict:

    profile = state["dataset_profile"]
    quality = state["data_quality"]

    prompt = f"""
You are ARQON SPECTRA,
the Dataset Analyst Agent of ARQON AI.

Analyze the supplied dataset statistics.

DATASET PROFILE:
{profile}

DATA QUALITY:
{quality}

Tasks:

1. Analyze dataset dimensions.
2. Identify missing values.
3. Identify duplicate records.
4. Analyze feature types.
5. Evaluate data quality.
6. Recommend preprocessing steps.

Rules:

- Use only supplied information.
- Never invent statistics.
- Do not execute code.
- Do not claim causation.
- Clearly mention limitations.

Provide a structured technical report.
"""

    try:

        response = llm.invoke(prompt)

        return {
            "dataset_analysis": response.content,
            "agent_messages": [
                "ARQON SPECTRA completed dataset analysis."
            ],
            "error": None
        }

    except Exception as exc:

        return {
            "error": str(exc),
            "agent_messages": [
                "ARQON SPECTRA analysis failed."
            ]
        }