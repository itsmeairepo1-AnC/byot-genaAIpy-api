"""
SAP Document Grounding retrieval client.

Extracted from notebook Step 1.5 — handles OAuth token caching and the
Document Grounding `/retrieval/search` endpoint.
"""

import time

import requests

from app.settings import (
    AICORE_AUTH_URL,
    AICORE_BASE_URL,
    AICORE_CLIENT_ID,
    AICORE_CLIENT_SECRET,
    AICORE_RESOURCE_GROUP,
    DATA_REPOSITORY_ID,
    HTTP_TIMEOUT_SECONDS,
    TOKEN_REFRESH_BUFFER_SECONDS,
    TOKEN_TIMEOUT_SECONDS,
)


class GroundingClient:
    def __init__(self) -> None:
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    # -- token management --------------------------------------------------

    def _get_token(self) -> str:
        now = time.time()
        if self._access_token and now < (
            self._token_expires_at - TOKEN_REFRESH_BUFFER_SECONDS
        ):
            return self._access_token

        resp = requests.post(
            f"{AICORE_AUTH_URL}/oauth/token",
            data={"grant_type": "client_credentials"},
            auth=(AICORE_CLIENT_ID, AICORE_CLIENT_SECRET),
            timeout=TOKEN_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        payload = resp.json()

        if "access_token" not in payload:
            raise RuntimeError(
                f"Token response missing 'access_token'. Keys: {list(payload.keys())}"
            )

        self._access_token = payload["access_token"]
        self._token_expires_at = now + int(payload.get("expires_in", 600))
        return self._access_token

    # -- chunk extraction ---------------------------------------------------

    @staticmethod
    def _source_from_metadata(metadata: list[dict]) -> str:
        for item in metadata:
            if item.get("key") == "id":
                values = item.get("value", [])
                if values:
                    return values[0]
        return "unknown"

    def _extract_chunks(self, payload: dict) -> list[tuple[str, str]]:
        chunks: list[tuple[str, str]] = []
        for filter_result in payload.get("results", []):
            for repo_result in filter_result.get("results", []):
                for doc in (
                    repo_result.get("dataRepository", {}).get("documents", [])
                ):
                    source = self._source_from_metadata(doc.get("metadata", []))
                    for chunk in doc.get("chunks", []):
                        content = (chunk.get("content") or "").strip()
                        if content:
                            chunks.append((source, content))
        return chunks

    # -- public API ---------------------------------------------------------

    def retrieve(
        self, query: str, max_chunks: int = 6
    ) -> tuple[str, list[str], int]:
        """
        Returns (formatted_context, unique_sources, chunk_count).
        """
        token = self._get_token()

        resp = requests.post(
            f"{AICORE_BASE_URL}/lm/document-grounding/retrieval/search",
            json={
                "query": query,
                "filters": [
                    {
                        "id": "supplier_docs",
                        "dataRepositories": [DATA_REPOSITORY_ID],
                        "dataRepositoryType": "vector",
                    }
                ],
                "maxChunkCount": max_chunks,
            },
            headers={
                "Authorization": f"Bearer {token}",
                "AI-Resource-Group": AICORE_RESOURCE_GROUP,
            },
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()

        chunks = self._extract_chunks(resp.json())

        if not chunks:
            return (
                "No relevant grounded context was retrieved. "
                "Try rephrasing your query or check that documents are indexed.",
                [],
                0,
            )

        formatted = [f"[Source: {src}]\n{txt}" for src, txt in chunks]
        context = "\n\n---\n\n".join(formatted)
        unique_sources = sorted({src for src, _ in chunks})
        return context, unique_sources, len(chunks)


grounding_client = GroundingClient()


def retrieve_grounding_context(
    query: str, max_chunks: int = 6
) -> tuple[str, list[str], int]:
    return grounding_client.retrieve(query, max_chunks)
