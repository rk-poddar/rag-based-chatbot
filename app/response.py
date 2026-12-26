
import json
import logging
import os

from datetime import date, datetime
from decimal import Decimal


# -----------------------------------
# CONFIGURATION
# -----------------------------------

logger = logging.getLogger()
logger.setLevel(logging.INFO)

ALLOWED_ORIGIN = os.getenv(
    "ALLOWED_ORIGIN",
    "*"
)

HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
    "Access-Control-Allow-Headers": (
        "Content-Type,Authorization"
    ),
    "Access-Control-Allow-Methods": "OPTIONS,GET,POST"
}


# -----------------------------------
# JSON SERIALIZER
# -----------------------------------

def json_default(value):
    """
    Handle Python objects that are not JSON serializable.
    """

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Decimal):
        return int(value) if value % 1 == 0 else float(value)

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable"
    )


def serialize_response(data):
    """
    Convert response data into JSON.

    Supports:
    - datetime
    - date
    - Decimal
    - Nested dictionaries and lists
    """

    return json.dumps(
        data,
        ensure_ascii=False,
        default=json_default
    )


# -----------------------------------
# API RESPONSE BUILDER
# -----------------------------------

def build_response(
    response_body,
    status_code=200
):
    """
    Build a standardized API Gateway response.
    """

    return {
        "statusCode": status_code,
        "headers": HEADERS,
        "body": serialize_response(response_body),
        "isBase64Encoded": False
    }


# -----------------------------------
# SUCCESS RESPONSE
# -----------------------------------

def success_response(
    data=None,
    status_code=200
):
    """
    Generate a standardized successful API response.

    Example:
    {
        "success": true,
        "data": {
            "answer": "Markdown answer",
            "visualizations": []
        }
    }
    """

    response_body = {
        "success": True,
        "data": data
    }

    return build_response(
        response_body,
        status_code
    )


# -----------------------------------
# ERROR RESPONSE
# -----------------------------------

def error_response(
    message,
    status_code=400
):
    """
    Generate a standardized error API response.
    """

    if not isinstance(message, str):
        message = "An unexpected error occurred"

    response_body = {
        "success": False,
        "error": message
    }

    return build_response(
        response_body,
        status_code
    )
