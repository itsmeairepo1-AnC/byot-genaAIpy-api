"""
Thin wrapper around SAP Gen AI Hub OrchestrationService.

Extracted from notebook Step 1.7 — deterministic grounded Q&A.
"""

from typing import Any

from gen_ai_hub.orchestration.models.config import OrchestrationConfig
from gen_ai_hub.orchestration.models.llm import LLM
from gen_ai_hub.orchestration.models.message import SystemMessage, UserMessage
from gen_ai_hub.orchestration.models.template import Template
from gen_ai_hub.orchestration.service import OrchestrationService

from app.grounding_client import retrieve_grounding_context
from app.settings import MODEL_NAME, ORCH_DEPLOYMENT_URL

orchestration_service = OrchestrationService(api_url=ORCH_DEPLOYMENT_URL)


def grounded_query(
    question: str,
    system_role: str = "You are a procurement analyst.",
    max_chunks: int = 6,
) -> dict[str, Any]:
    """
    Deterministic grounded Q&A pipeline:
      1. Retrieve relevant chunks from SAP Document Grounding
      2. Augment the prompt with grounded context
      3. Generate answer via OrchestrationService
    """
    context, sources, chunk_count = retrieve_grounding_context(
        question, max_chunks=max_chunks
    )
    is_grounded = chunk_count > 0

    if not is_grounded:
        user_prompt = (
            "No relevant documents were found for this query. "
            "Please indicate that you cannot answer based on the available "
            "grounded context, and suggest the user try rephrasing their "
            f"question.\n\nQuestion: {question}"
        )
    else:
        user_prompt = (
            "Use only the grounded context below. If evidence is missing, "
            f"say so.\n\nGrounded context:\n{context}\n\nQuestion: {question}"
        )

    response = orchestration_service.run(
        config=OrchestrationConfig(
            template=Template(
                messages=[
                    SystemMessage(system_role),
                    UserMessage(user_prompt),
                ]
            ),
            llm=LLM(name=MODEL_NAME),
        )
    )

    answer = response.orchestration_result.choices[0].message.content

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "chunk_count": chunk_count,
        "grounded": is_grounded,
    }
