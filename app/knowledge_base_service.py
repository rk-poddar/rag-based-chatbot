
import logging
import os

import boto3
from botocore.exceptions import ClientError, BotoCoreError


# -----------------------------------
# AWS CONFIGURATION
# -----------------------------------

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID")

DEFAULT_NUMBER_OF_RESULTS = 5
MAX_NUMBER_OF_RESULTS = 100

logger = logging.getLogger()
logger.setLevel(logging.INFO)


# -----------------------------------
# VALIDATE CONFIGURATION
# -----------------------------------

if not KNOWLEDGE_BASE_ID:
    raise ValueError(
        "KNOWLEDGE_BASE_ID environment variable is not configured"
    )


# -----------------------------------
# BEDROCK KNOWLEDGE BASE CLIENT
# -----------------------------------

bedrock_agent_runtime = boto3.client(
    service_name="bedrock-agent-runtime",
    region_name=AWS_REGION
)


# -----------------------------------
# RETRIEVE FROM KNOWLEDGE BASE
# -----------------------------------

def retrieve_from_knowledge_base(
    query,
    number_of_results=DEFAULT_NUMBER_OF_RESULTS
):
    """
    Retrieve relevant documents from Amazon Bedrock Knowledge Base.

    Args:
        query (str): User's search query.
        number_of_results (int): Maximum number of results to retrieve.

    Returns:
        dict: Retrieved knowledge base documents and metadata.
    """

    # -----------------------------------
    # VALIDATE QUERY
    # -----------------------------------

    if not isinstance(query, str) or not query.strip():
        raise ValueError("A valid query is required")

    query = query.strip()

    # -----------------------------------
    # VALIDATE RESULT LIMIT
    # -----------------------------------

    if (
        not isinstance(number_of_results, int)
        or isinstance(number_of_results, bool)
        or not 1 <= number_of_results <= MAX_NUMBER_OF_RESULTS
    ):
        raise ValueError(
            f"number_of_results must be between 1 and {MAX_NUMBER_OF_RESULTS}"
        )

    logger.info(
        "Starting Knowledge Base retrieval. Query length: %s",
        len(query)
    )

    try:

        # -----------------------------------
        # BEDROCK RETRIEVAL
        # -----------------------------------

        response = bedrock_agent_runtime.retrieve(
            knowledgeBaseId=KNOWLEDGE_BASE_ID,

            retrievalQuery={
                "text": query
            },

            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": number_of_results
                }
            }
        )

        # -----------------------------------
        # PROCESS RETRIEVED DOCUMENTS
        # -----------------------------------

        results = []

        for item in response.get("retrievalResults", []):

            content = item.get("content") or {}

            text = content.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            results.append({
                "content": text.strip(),
                "score": item.get("score"),
                "location": item.get("location", {}),
                "metadata": item.get("metadata", {})
            })

        logger.info(
            "Knowledge Base retrieval completed. Results: %s",
            len(results)
        )

        # -----------------------------------
        # RETURN RESULTS
        # -----------------------------------

        return {
            "query": query,
            "total": len(results),
            "results": results
        }

    except (ClientError, BotoCoreError):

        logger.exception(
            "Amazon Bedrock Knowledge Base retrieval failed"
        )

        raise
