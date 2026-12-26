
import base64
import json
import logging
import os

import boto3
from botocore.exceptions import ClientError

from .bedrock_service import (
    detect_prompt_mode,
    generate_answer_by_manual_prompt_mode
)

from .knowledge_base_service import retrieve_from_knowledge_base

from .serpapi_service import search_google_ai_mode

from .dynamodb_service import (
    get_previous_context,
    save_conversation,
    get_conversations_by_email
)

from .response import (
    success_response,
    error_response
)

# -----------------------------------
# CONFIGURATION
# -----------------------------------

logger = logging.getLogger()
logger.setLevel(logging.INFO)

AWS_REGION = os.getenv(
    "AWS_REGION",
    "us-east-1"
)

BUCKET_NAME = os.environ["S3_BUCKET_NAME"]

UPLOAD_PREFIX = os.getenv(
    "S3_UPLOAD_PREFIX",
    "knowledge-base"
).strip("/")

FILE_URL_EXPIRATION = int(
    os.getenv(
        "FILE_URL_EXPIRATION_SECONDS",
        "3600"
    )
)

MAX_QUERY_LENGTH = 10000
MAX_ATTACHMENTS = 10

KNOWLEDGE_PROMPT_MODE = "knowledge_assistant"
SEARCH_PROMPT_MODE = "search"
JSON_PROMPT_MODE = "json_generator"

s3_client = boto3.client(
    "s3",
    region_name=AWS_REGION
)


# -----------------------------------
# REQUEST BODY PARSER
# -----------------------------------

def parse_request_body(event):
    """
    Parse API Gateway or direct Lambda request body.
    Supports base64-encoded JSON.
    """

    body = event.get("body")

    if body is None:
        return event

    if event.get("isBase64Encoded") and isinstance(body, str):
        try:
            body = base64.b64decode(
                body,
                validate=True
            ).decode("utf-8")

        except Exception as error:
            raise ValueError(
                "Invalid base64 request body"
            ) from error

    if isinstance(body, str):
        return json.loads(body)

    if isinstance(body, dict):
        return body

    raise ValueError("Invalid request body")


# -----------------------------------
# NORMALIZE AI RESPONSE
# -----------------------------------

def normalize_ai_response(ai_response):
    """
    Normalize Bedrock response into a consistent structure.

    Expected response:

    {
        "answer": "Markdown response",
        "visualizations": []
    }

    Backward compatibility:
    - Supports existing string responses.
    - Supports JSON Generator raw JSON responses.
    """

    # -----------------------------------
    # STRING RESPONSE
    # -----------------------------------

    if isinstance(ai_response, str):

        answer = ai_response.strip()

        # Some models may return the structured response
        # as a JSON string rather than a Python dictionary.
        try:
            parsed_response = json.loads(answer)

            if (
                isinstance(parsed_response, dict)
                and "answer" in parsed_response
                and "visualizations" in parsed_response
            ):
                return normalize_ai_response(
                    parsed_response
                )

        except (json.JSONDecodeError, TypeError):
            pass

        # Preserve plain Markdown or raw JSON Generator output.
        return {
            "answer": answer,
            "visualizations": []
        }

    # -----------------------------------
    # DICTIONARY RESPONSE
    # -----------------------------------

    if isinstance(ai_response, dict):

        answer = ai_response.get("answer", "")

        visualizations = ai_response.get(
            "visualizations",
            []
        )

        if not isinstance(answer, str):
            logger.warning(
                "AI response answer is not a string"
            )
            answer = str(answer)

        if not isinstance(visualizations, list):
            logger.warning(
                "AI visualizations is not a list. "
                "Returning an empty list."
            )
            visualizations = []

        # Keep only dictionary chart specifications.
        valid_visualizations = []

        for chart in visualizations:

            if not isinstance(chart, dict):
                logger.warning(
                    "Skipping invalid visualization item"
                )
                continue

            valid_visualizations.append(chart)

        return {
            "answer": answer.strip(),
            "visualizations": valid_visualizations
        }

    raise ValueError(
        "Unsupported AI response format"
    )


# -----------------------------------
# VALIDATE USER AND SESSION
# -----------------------------------

def validate_user_and_session(
    user_email,
    session_id
):

    if (
        not isinstance(user_email, str)
        or not user_email.strip()
    ):
        raise ValueError(
            "Valid user_email is required"
        )

    if (
        not isinstance(session_id, str)
        or not session_id.strip()
    ):
        raise ValueError(
            "Valid session_id is required"
        )

    user_email = user_email.strip().lower()
    session_id = session_id.strip()

    if len(user_email) > 254:
        raise ValueError("Invalid user_email")

    if len(session_id) > 128:
        raise ValueError("Invalid session_id")

    return user_email, session_id


# -----------------------------------
# VALIDATE ATTACHMENTS
# -----------------------------------

def validate_attachments(
    attachments,
    user_email,
    session_id
):

    if attachments is None:
        return []

    if not isinstance(attachments, list):
        raise ValueError(
            "attachments must be a list"
        )

    if len(attachments) > MAX_ATTACHMENTS:
        raise ValueError(
            f"Maximum {MAX_ATTACHMENTS} attachments are allowed"
        )

    expected_prefix = (
        f"{UPLOAD_PREFIX}/{user_email}/{session_id}/"
    )

    validated = []

    for attachment in attachments:

        if not isinstance(attachment, dict):
            raise ValueError(
                "Invalid attachment format"
            )

        object_key = attachment.get("object_key")

        if (
            not isinstance(object_key, str)
            or not object_key.strip()
        ):
            raise ValueError(
                "Valid object_key is required"
            )

        object_key = object_key.strip()

        if not object_key.startswith(expected_prefix):
            raise ValueError(
                "Attachment does not belong to this session"
            )

        filename = object_key.rsplit("/", 1)[-1]

        if not filename or filename in {".", ".."}:
            raise ValueError(
                "Invalid attachment filename"
            )

        content_type = attachment.get("content_type")

        if (
            not isinstance(content_type, str)
            or not content_type.strip()
        ):
            content_type = "application/octet-stream"

        validated.append({
            "object_key": object_key,
            "filename": filename,
            "content_type": content_type.strip()
        })

    return validated


# -----------------------------------
# NORMALIZE FILE INPUT
# -----------------------------------

def get_request_attachments(
    body,
    user_email,
    session_id
):

    attachments = body.get("attachments")
    object_key = body.get("object_key")

    if attachments is not None and object_key is not None:
        raise ValueError(
            "Provide either object_key or attachments, not both"
        )

    if object_key is not None:

        if (
            not isinstance(object_key, str)
            or not object_key.strip()
        ):
            raise ValueError(
                "Invalid object_key"
            )

        attachments = [{
            "object_key": object_key.strip()
        }]

    return validate_attachments(
        attachments=attachments,
        user_email=user_email,
        session_id=session_id
    )


# -----------------------------------
# VERIFY S3 OBJECTS
# -----------------------------------

def verify_attachments(attachments):
    """
    Verify that uploaded S3 objects exist.
    """

    for attachment in attachments:

        try:

            s3_client.head_object(
                Bucket=BUCKET_NAME,
                Key=attachment["object_key"]
            )

        except ClientError as error:

            error_code = error.response.get(
                "Error", {}
            ).get("Code")

            if error_code in {
                "404",
                "NoSuchKey",
                "NotFound"
            }:
                raise ValueError(
                    f"Attachment not found: "
                    f"{attachment['filename']}"
                )

            raise


# -----------------------------------
# GENERATE TEMPORARY FILE URLS
# -----------------------------------

def add_attachment_urls(conversations):
    """
    Generate temporary download URLs for attachments.
    """

    for conversation in conversations:

        attachments = conversation.get(
            "attachments",
            []
        )

        for attachment in attachments:

            object_key = attachment.get("object_key")

            if not object_key:
                attachment["file_url"] = None
                continue

            try:

                attachment["file_url"] = (
                    s3_client.generate_presigned_url(
                        ClientMethod="get_object",
                        Params={
                            "Bucket": BUCKET_NAME,
                            "Key": object_key
                        },
                        ExpiresIn=FILE_URL_EXPIRATION
                    )
                )

            except ClientError:

                logger.exception(
                    "Unable to generate attachment URL"
                )

                attachment["file_url"] = None

    return conversations


# -----------------------------------
# BUILD KNOWLEDGE CONTEXT
# -----------------------------------

def build_knowledge_context(retrieval_results):
    """
    Convert Knowledge Base retrieval results into prompt context.
    """

    context_parts = []

    for index, item in enumerate(
        retrieval_results,
        start=1
    ):

        content = item.get("content", "")

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        location = item.get("location", {})
        score = item.get("score")

        context_parts.append(
            f"""
SOURCE {index}
Location: {json.dumps(location, default=str)}
Relevance score: {score}

Content:
{content}
"""
        )

    return "\n\n".join(context_parts)


# -----------------------------------
# GET CONVERSATIONS
# -----------------------------------

def handle_get_request(event):
    """
    Retrieve conversation history.

    Supports:
    - All sessions for a user.
    - Messages from a specific session.
    - Previously saved chart visualizations.
    """

    params = event.get("queryStringParameters") or {}

    user_email = params.get("user_email")
    session_id = params.get("session_id")

    if (
        not isinstance(user_email, str)
        or not user_email.strip()
    ):
        return error_response(
            "Valid user_email is required",
            400
        )

    user_email = user_email.strip().lower()

    if session_id is not None:

        if (
            not isinstance(session_id, str)
            or not session_id.strip()
        ):
            return error_response(
                "Valid session_id is required",
                400
            )

        session_id = session_id.strip()

    conversations = get_conversations_by_email(
        user_email=user_email,
        session_id=session_id,
        limit=50
    )

    # Maintain compatibility with older DynamoDB records.
    for conversation in conversations:

        conversation.setdefault(
            "visualizations",
            []
        )

        conversation.setdefault(
            "attachments",
            []
        )

    conversations = add_attachment_urls(
        conversations
    )

    return success_response({
        "user_email": user_email,
        "session_id": session_id,
        "total": len(conversations),
        "conversations": conversations
    })


# -----------------------------------
# CHAT REQUEST
# -----------------------------------

def handle_chat_request(event):
    """
    Process chat request using:
    - Knowledge Base RAG
    - Google AI Mode search
    - Automatic Bedrock prompt modes
    - Chart visualization generation
    """

    body = parse_request_body(event)

    if not isinstance(body, dict):
        return error_response(
            "Request body must be a JSON object",
            400
        )

    user_email = body.get("user_email")
    session_id = body.get("session_id")
    query = body.get("query")

    user_email, session_id = validate_user_and_session(
        user_email,
        session_id
    )

    if (
        not isinstance(query, str)
        or not query.strip()
    ):
        return error_response(
            "Valid query is required",
            400
        )

    query = query.strip()

    if len(query) > MAX_QUERY_LENGTH:
        return error_response(
            "Query exceeds allowed length",
            400
        )

    # -----------------------------------
    # ATTACHMENT HANDLING
    # -----------------------------------

    attachments = get_request_attachments(
        body=body,
        user_email=user_email,
        session_id=session_id
    )

    if attachments:
        verify_attachments(attachments)

    # -----------------------------------
    # PREVIOUS CONVERSATION CONTEXT
    # -----------------------------------

    previous_context = get_previous_context(
        session_id=session_id,
        limit=10
    )

    # -----------------------------------
    # VALIDATE RAG OPTION
    # -----------------------------------

    rag_enabled = body.get(
        "rag_enabled",
        False
    )

    if not isinstance(rag_enabled, bool):
        raise ValueError(
            "rag_enabled must be a boolean"
        )

    retrieved_results = []
    search_results = {}

    ai_response = None
    detected_mode = None

    # -----------------------------------
    # RAG / KNOWLEDGE BASE ROUTING
    # -----------------------------------

    if rag_enabled:

        logger.info(
            "RAG mode enabled"
        )

        kb_response = retrieve_from_knowledge_base(
            query=query,
            number_of_results=5
        )

        retrieved_results = kb_response.get(
            "results",
            []
        )

        knowledge_context = build_knowledge_context(
            retrieved_results
        )

        detected_mode = KNOWLEDGE_PROMPT_MODE

        ai_response = generate_answer_by_manual_prompt_mode(
            query=query,
            prompt_mode=detected_mode,
            previous_context=previous_context,
            knowledge_context=knowledge_context
        )

        logger.info(
            "Knowledge Base retrieval completed. Documents: %s",
            len(retrieved_results)
        )

    else:

        # -----------------------------------
        # AUTOMATIC PROMPT MODE DETECTION
        # -----------------------------------

        logger.info(
            "Detecting prompt mode"
        )

        detected_mode = detect_prompt_mode(
            query=query,
            previous_context=previous_context
        )

        logger.info(
            "Detected prompt mode: %s",
            detected_mode
        )

        # -----------------------------------
        # WEB SEARCH ROUTING
        # -----------------------------------

        if detected_mode == SEARCH_PROMPT_MODE:

            logger.info(
                "Web search mode enabled"
            )

            search_results = search_google_ai_mode(
                query
            )

            search_context = json.dumps(
                search_results,
                ensure_ascii=False,
                default=str
            )

            ai_response = generate_answer_by_manual_prompt_mode(
                query=query,
                prompt_mode=SEARCH_PROMPT_MODE,
                previous_context=previous_context,
                knowledge_context=search_context
            )

            logger.info(
                "Web search completed. References: %s",
                len(search_results.get("references", []))
            )

        # -----------------------------------
        # NORMAL BEDROCK ROUTING
        # -----------------------------------

        else:

            ai_response = generate_answer_by_manual_prompt_mode(
                query=query,
                prompt_mode=detected_mode,
                previous_context=previous_context
            )

    # -----------------------------------
    # NORMALIZE AI RESPONSE
    # -----------------------------------

    normalized_response = normalize_ai_response(
        ai_response
    )

    answer = normalized_response["answer"]

    visualizations = normalized_response[
        "visualizations"
    ]

    logger.info(
        "AI response generated. Prompt mode: %s, "
        "Visualizations: %s",
        detected_mode,
        len(visualizations)
    )

    # -----------------------------------
    # SAVE CONVERSATION
    # -----------------------------------

    saved_record = save_conversation(
        session_id=session_id,
        user_email=user_email,
        query=query,
        answer=answer,
        attachments=attachments,
        visualizations=visualizations
    )

    # -----------------------------------
    # GENERATE ATTACHMENT URLS
    # -----------------------------------

    response_attachments = [
        dict(attachment)
        for attachment in attachments
    ]

    add_attachment_urls([
        {
            "attachments": response_attachments
        }
    ])

    # -----------------------------------
    # API RESPONSE
    # -----------------------------------

    return success_response({
        "session_id": session_id,
        "user_email": user_email,
        "query": query,

        # Markdown assistant response.
        "answer": answer,

        # Recharts visualization specifications.
        "visualizations": visualizations,

        "prompt_mode": detected_mode,
        "rag_enabled": rag_enabled,

        "retrieved_documents": len(
            retrieved_results
        ),

        "search_results": search_results,

        "search_references": search_results.get(
            "references",
            []
        ),

        "attachments": response_attachments,

        "created_at": saved_record["created_at"]
    })


# -----------------------------------
# MAIN LAMBDA HANDLER
# -----------------------------------

def lambda_handler(event, context):

    try:

        method = (
            event.get("httpMethod")
            or event.get("requestContext", {})
                .get("http", {})
                .get("method")
        )

        logger.info(
            "Lambda request received. Method: %s, Request ID: %s",
            method,
            getattr(context, "aws_request_id", None)
        )

        # -----------------------------------
        # CORS PREFLIGHT
        # -----------------------------------

        if method == "OPTIONS":

            return success_response({
                "message": "CORS preflight successful"
            })

        # -----------------------------------
        # GET REQUEST
        # -----------------------------------

        if method == "GET":
            return handle_get_request(event)

        # -----------------------------------
        # POST REQUEST
        # -----------------------------------

        if method == "POST":
            return handle_chat_request(event)

        # -----------------------------------
        # UNSUPPORTED METHOD
        # -----------------------------------

        return error_response(
            "Method not allowed",
            405
        )

    except json.JSONDecodeError:

        return error_response(
            "Invalid JSON body",
            400
        )

    except ValueError as error:

        logger.warning(
            "Validation error: %s",
            str(error)
        )

        return error_response(
            str(error),
            400
        )

    except Exception:

        logger.exception(
            "Chat support Lambda execution failed"
        )

        return error_response(
            "Internal server error",
            500
        )
