
import logging
import os

import serpapi
from .secret_manager import get_secret


logger = logging.getLogger()
logger.setLevel(logging.INFO)


def search_google_ai_mode(query):
    """
    Search the web using SerpApi Google AI Mode.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("A valid search query is required")

    secret_key = get_secret()

    if not secret_key:
        raise RuntimeError(
            "SERPAPI_API_KEY environment variable is not configured"
        )

    try:
        client = serpapi.Client(api_key=secret_key)

        response = client.search({
            "engine": "google_ai_mode",
            "q": query.strip(),
            "gl": "in",
            "hl": "en"
        })

        results = (
            response.as_dict()
            if hasattr(response, "as_dict")
            else response
        )

        text_blocks = results.get("text_blocks", [])
        references = results.get("references", [])

        logger.info(
            "Google AI Mode search completed. References: %s",
            len(references)
        )

        return {
            "query": query.strip(),
            "answer": results.get("reconstructed_markdown", ""),
            "text_blocks": text_blocks,
            "references": references,
            "total_references": len(references)
        }

    except Exception:
        logger.exception("SerpApi Google AI Mode search failed")
        raise
