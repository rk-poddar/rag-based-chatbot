import logging
import os
from datetime import datetime, timezone
from decimal import Decimal
from math import isfinite

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import BotoCoreError, ClientError


# --------------------------------------------------
# Configuration
# --------------------------------------------------

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

TABLE_NAME = os.getenv("CHAT_HISTORY_TABLE", "chat_support")
GSI_NAME = os.getenv("CHAT_HISTORY_GSI", "user-email")

DEFAULT_CONTEXT_LIMIT = 10
DEFAULT_CONVERSATION_LIMIT = 50
MAX_VISUALIZATIONS = 20

logger = logging.getLogger()
logger.setLevel(logging.INFO)


# --------------------------------------------------
# DynamoDB Resource
# --------------------------------------------------

dynamodb = boto3.resource(
    "dynamodb",
    region_name=AWS_REGION,
)

table = dynamodb.Table(TABLE_NAME)


# --------------------------------------------------
# Validation Helpers
# --------------------------------------------------

def validate_required_string(value, field_name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required")

    return value.strip()


def validate_limit(limit, field_name="limit"):
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError(f"{field_name} must be a positive integer")

    return limit


def validate_attachments(attachments):
    if attachments is None:
        return []

    if not isinstance(attachments, list):
        raise ValueError("attachments must be a list")

    if not all(isinstance(item, dict) for item in attachments):
        raise ValueError("Each attachment must be an object")

    return attachments


def validate_visualizations(visualizations):
    if visualizations is None:
        return []

    if not isinstance(visualizations, list):
        raise ValueError("visualizations must be a list")

    if len(visualizations) > MAX_VISUALIZATIONS:
        raise ValueError(
            f"Maximum {MAX_VISUALIZATIONS} visualizations are allowed"
        )

    supported_types = {"bar", "line", "area", "pie"}

    for chart in visualizations:
        if not isinstance(chart, dict):
            raise ValueError("Each visualization must be an object")

        if chart.get("type") not in supported_types:
            raise ValueError("Unsupported visualization type")

        if not isinstance(chart.get("id"), str) or not chart["id"].strip():
            raise ValueError("Each visualization must have a valid id")

        if (
            not isinstance(chart.get("title"), str)
            or not chart["title"].strip()
        ):
            raise ValueError("Each visualization must have a valid title")

        if not isinstance(chart.get("data"), list) or not chart["data"]:
            raise ValueError("Each visualization must have a non-empty data list")

    return visualizations


# --------------------------------------------------
# DynamoDB Data Conversion
# --------------------------------------------------

def convert_floats_to_decimal(value):
    """
    boto3 DynamoDB resource does not accept Python float values.
    Convert floats recursively to Decimal before writing.

    This also handles chart data nested inside lists and dictionaries.
    """
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("DynamoDB does not support NaN or infinity")

        return Decimal(str(value))

    if isinstance(value, dict):
        return {
            key: convert_floats_to_decimal(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            convert_floats_to_decimal(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            convert_floats_to_decimal(item)
            for item in value
        ]

    return value


# --------------------------------------------------
# GET PREVIOUS CHAT CONTEXT
# --------------------------------------------------

def get_previous_context(
    session_id,
    limit=DEFAULT_CONTEXT_LIMIT,
):
    """
    Retrieve the latest messages from a chat session.
    Return them in chronological order.
    """
    session_id = validate_required_string(session_id, "session_id")
    limit = validate_limit(limit)

    try:
        response = table.query(
            KeyConditionExpression=Key("session_id").eq(session_id),
            ScanIndexForward=False,
            Limit=limit,
        )

        records = response.get("Items", [])

        # Query returns newest records first.
        records.reverse()

        context = []

        for record in records:
            user_query = record.get("query", "")
            assistant_answer = record.get("answer", "")

            context.append(
                f"User: {user_query}\n"
                f"Assistant: {assistant_answer}"
            )

        return "\n\n".join(context)

    except (ClientError, BotoCoreError):
        logger.exception(
            "Failed to retrieve previous chat context. Session ID: %s",
            session_id,
        )
        raise


# --------------------------------------------------
# SAVE CONVERSATION
# --------------------------------------------------

def save_conversation(
    session_id,
    user_email,
    query,
    answer,
    attachments=None,
    visualizations=None,
):
    """
    Save one user/assistant exchange in DynamoDB.

    Stored fields:
    - session_id
    - user_email
    - created_at
    - query
    - answer
    - attachments
    - visualizations

    Chart floats are converted to Decimal because DynamoDB does not
    support Python float values through boto3's resource interface.
    """
    session_id = validate_required_string(session_id, "session_id")
    user_email = validate_required_string(user_email, "user_email")
    query = validate_required_string(query, "query")

    if not isinstance(answer, str):
        raise ValueError("answer must be a string")

    attachments = validate_attachments(attachments)
    visualizations = validate_visualizations(visualizations)

    created_at = datetime.now(timezone.utc).isoformat()

    item = {
        "session_id": session_id,
        "user_email": user_email,
        "created_at": created_at,
        "query": query,
        "answer": answer,
        "attachments": attachments,
        "visualizations": visualizations,
    }

    # Convert nested floats before passing the item to DynamoDB.
    item = convert_floats_to_decimal(item)

    try:
        table.put_item(Item=item)

        logger.info(
            "Conversation saved. Session ID: %s, visualizations: %s",
            session_id,
            len(visualizations),
        )

        return {
            "session_id": session_id,
            "user_email": user_email,
            "created_at": created_at,
            "attachments": attachments,
            "visualizations": visualizations,
        }

    except (ClientError, BotoCoreError):
        logger.exception(
            "Failed to save conversation. Session ID: %s",
            session_id,
        )
        raise


# --------------------------------------------------
# GET CONVERSATIONS BY EMAIL
# --------------------------------------------------

def get_conversations_by_email(
    user_email,
    session_id=None,
    limit=DEFAULT_CONVERSATION_LIMIT,
):
    """
    Retrieve conversations belonging to a user.

    If session_id is provided:
        Return messages from that session, newest first.

    If session_id is not provided:
        Return the latest record for each unique session.

    Older records without attachments or visualizations remain supported.
    """
    user_email = validate_required_string(user_email, "user_email")
    limit = validate_limit(limit)

    if session_id is not None:
        session_id = validate_required_string(session_id, "session_id")

    try:
        query_params = {
            "IndexName": GSI_NAME,
            "KeyConditionExpression": Key("user_email").eq(user_email),
            "ScanIndexForward": False,
        }

        records = []

        # Read all pages so the latest session records can be selected
        # correctly even when the user's history spans multiple pages.
        while True:
            response = table.query(**query_params)
            records.extend(response.get("Items", []))

            last_evaluated_key = response.get("LastEvaluatedKey")

            if not last_evaluated_key:
                break

            query_params["ExclusiveStartKey"] = last_evaluated_key

        if session_id:
            session_records = [
                record
                for record in records
                if record.get("session_id") == session_id
            ]

            selected_records = session_records[:limit]

        else:
            unique_sessions = {}

            # Results are newest first, so the first record per session
            # is the latest record for that session.
            for record in records:
                current_session_id = record.get("session_id")

                if (
                    current_session_id
                    and current_session_id not in unique_sessions
                ):
                    unique_sessions[current_session_id] = record

            selected_records = list(unique_sessions.values())[:limit]

        # Backward compatibility for records created before chart support.
        for record in selected_records:
            record.setdefault("attachments", [])
            record.setdefault("visualizations", [])

        return selected_records

    except (ClientError, BotoCoreError):
        logger.exception(
            "Failed to retrieve conversations for user: %s",
            user_email,
        )
        raise
