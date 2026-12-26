
import json
import logging
import boto3

from botocore.exceptions import ClientError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

AWS_REGION = "us-east-1"
SECRET_NAME = "SERPAPI_KEY"


def get_secret():
    """
    Retrieve SerpApi API key from AWS Secrets Manager.
    """

    try:
        client = boto3.client(
            "secretsmanager",
            region_name=AWS_REGION
        )

        response = client.get_secret_value(
            SecretId=SECRET_NAME
        )

        secret_string = response.get("SecretString")

        if not secret_string:
            raise ValueError("SecretString is empty or unavailable.")

        # Convert JSON string into Python dictionary
        secret_data = json.loads(secret_string)

        api_key = secret_data.get("SERPAPI_API_KEY")

        if not api_key:
            raise ValueError(
                "SERPAPI_API_KEY was not found in Secrets Manager."
            )

        return api_key

    except ClientError:
        logger.exception("Failed to retrieve secret from AWS Secrets Manager.")
        raise

    except (json.JSONDecodeError, ValueError):
        logger.exception("Invalid SerpApi secret configuration.")
        raise
