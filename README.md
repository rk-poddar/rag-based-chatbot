# RAG Based Chatbot

A Python AWS Lambda chatbot that uses Amazon Bedrock, a Bedrock Knowledge Base,
optional SerpApi web search, DynamoDB chat history, and S3 attachment URLs.

## Project structure

```text
rag-chat-bot/
├── app/
│   ├── lambda_function.py       # Lambda entry point
│   ├── bedrock_service.py       # Bedrock model and prompt handling
│   ├── knowledge_base_service.py
│   ├── dynamodb_service.py
│   ├── serpapi_service.py
│   ├── secret.py
│   └── response.py
├── config/
│   └── system_prompt.yaml
├── tests/
├── requirements.txt
└── README.md
```

## Architecture

The Lambda handler receives API Gateway requests and routes them by HTTP
method. Chat requests are enriched with previous conversation context,
optional Knowledge Base retrieval, optional web search, and Bedrock response
generation.

## End-to-end flow

```mermaid
flowchart TD
    A["1. Client sends an HTTP request"] --> B{"2. Lambda method?"}

    B -->|"OPTIONS"| C["Return CORS preflight response"]
    B -->|"GET"| D["Validate user_email and session_id"]
    B -->|"POST"| E["Parse and validate request body"]

    D --> F["Load conversations from DynamoDB"]
    F --> G["Generate S3 attachment URLs"]
    G --> H["Return conversation history"]

    E --> I["Validate attachments"]
    I --> J["Load previous chat context from DynamoDB"]
    J --> K{"3. RAG enabled?"}

    K -->|"Yes"| L["Retrieve documents from Bedrock Knowledge Base"]
    L --> M["Build knowledge context"]
    M --> N["Generate answer with Bedrock"]

    K -->|"No"| O["Detect prompt mode with Bedrock"]
    O --> P{"4. Search mode?"}

    P -->|"Yes"| Q["Get SerpApi key from AWS Secrets Manager"]
    Q --> R["Search Google AI Mode through SerpApi"]
    R --> S["Generate answer with Bedrock"]

    P -->|"No"| T["Generate answer with Bedrock"]

    N --> U["Normalize answer and visualizations"]
    S --> U
    T --> U

    U --> V["Save query, answer, attachments, and charts to DynamoDB"]
    V --> W["Generate S3 attachment URLs"]
    W --> X["Return JSON response"]

    C --> Y["5. Client receives response"]
    H --> Y
    X --> Y
```

The main request path is:

1. The client sends an API Gateway request to the Lambda handler.
2. `OPTIONS` returns a CORS response, `GET` retrieves chat history, and `POST`
   processes a chat request.
3. A chat request is validated, and previous conversation context is loaded
   from DynamoDB.
4. When RAG is enabled, the handler retrieves relevant documents from the
   Bedrock Knowledge Base and sends that context to Bedrock.
5. Without RAG, Bedrock detects the prompt mode. Search mode retrieves the
   SerpApi key from Secrets Manager, performs a Google AI Mode search, and
   sends the search context to Bedrock.
6. The answer is normalized, saved to DynamoDB, and returned with optional
   chart specifications and presigned S3 attachment URLs.

## Requirements

- Python 3.10 or newer
- AWS credentials with access to the required AWS services
- An Amazon Bedrock model and Knowledge Base
- A DynamoDB table and S3 bucket

Install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Environment variables

| Variable                      | Required | Default                   | Purpose                         |
| ----------------------------- | -------: | ------------------------- | ------------------------------- |
| `AWS_REGION`                  |       No | `us-east-1`               | AWS region                      |
| `MODEL_ID`                    |       No | `us.amazon.nova-pro-v1:0` | Bedrock model ID                |
| `KNOWLEDGE_BASE_ID`           |      Yes | —                         | Bedrock Knowledge Base ID       |
| `S3_BUCKET_NAME`              |      Yes | —                         | Bucket for attachment URLs      |
| `S3_UPLOAD_PREFIX`            |       No | `knowledge-base`          | Prefix used for attachment keys |
| `FILE_URL_EXPIRATION_SECONDS` |       No | `3600`                    | Presigned URL lifetime          |
| `CHAT_HISTORY_TABLE`          |       No | `chat_support`            | DynamoDB table name             |
| `CHAT_HISTORY_GSI`            |       No | `user-email`              | DynamoDB user-email GSI         |
| `ALLOWED_ORIGIN`              |       No | `*`                       | CORS allowed origin             |

SerpApi credentials are read from AWS Secrets Manager using the secret name
`SERPAPI_KEY`. The secret JSON must contain `SERPAPI_API_KEY`.

## AWS resources

### DynamoDB

The chat table requires a `session_id` partition key. The configured GSI must
use `user_email` as its partition key.

Each saved item contains:

- `session_id`
- `user_email`
- `created_at`
- `query`
- `answer`
- `attachments`
- `visualizations`

### S3

The Lambda expects attachment keys to be stored under the configured S3
upload prefix. It generates presigned URLs for attachments returned to users.

### IAM permissions

The Lambda execution role needs permissions for:

- Bedrock model invocation
- Bedrock Knowledge Base retrieval
- DynamoDB queries and writes
- S3 object reads
- Secrets Manager secret retrieval

## Lambda handler

`app/lambda_function.py` exposes `lambda_handler(event, context)` for an AWS
Lambda proxy integration. It supports:

- `POST` with a JSON body containing a non-empty `query`.
- Required `user_email` and `session_id` values for chat requests.
- Optional `rag_enabled` and attachment data.
- Base64-encoded request bodies when `isBase64Encoded` is `true`.
- `GET` with `user_email` to load all conversations for a user.
- `GET` with `user_email` and `session_id` to load one conversation session.
- `OPTIONS` for CORS preflight responses.
- A `405` response for unsupported HTTP methods.

The handler returns API Gateway-style objects with `statusCode`, JSON
`content-type` headers, and a JSON `body`.

Set the Lambda handler to:

```text
app.lambda_function.lambda_handler
```

The deployment package must include the `app/` and `config/` directories.

Example direct invocation event:

```python
event = {
    "httpMethod": "POST",
    "body": (
        '{"query": "What is RAG?", '
        '"user_email": "user@example.com", '
        '"session_id": "session-123", '
        '"rag_enabled": true}'
    ),
}
```

The response body contains the session and user details, generated `answer`,
detected `prompt_mode`, optional `visualizations`, attachment data,
retrieved-document count, search results, and `created_at`.

When wired to API Gateway, the intended routes are:

| Method    | Route                        | Behavior                                                        |
| --------- | ---------------------------- | --------------------------------------------------------------- |
| `POST`    | `/query`                     | Run the chatbot and store the conversation                      |
| `GET`     | `/conversations`             | Load conversations using `user_email` and optional `session_id` |
| `OPTIONS` | `/query` or `/conversations` | Return CORS preflight response                                  |

Example `GET` query parameters:

```text
/conversations?user_email=user@example.com
/conversations?user_email=user@example.com&session_id=session-123
```

## Development notes

- Application modules are grouped under `app/` and use package-relative imports
  such as `from .bedrock_service import ...`.
- `app/bedrock_service.py` loads `config/system_prompt.yaml` relative to the
  project root, so the `config/` directory must be included in the deployment
  package.
- The workspace does not contain a tracked SAM template or deployment script.
  Lambda deployment configuration must be supplied separately.
- AWS clients are initialized when their modules are imported. Tests should mock
  these clients or set the required environment variables before importing
  the application modules.
