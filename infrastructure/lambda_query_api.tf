data "aws_caller_identity" "current" {}

locals {
  ssm_param_prefix = "/${var.project_name}/${var.environment}"
}

resource "aws_cloudwatch_log_group" "query_api" {
  name              = "/aws/lambda/${var.project_name}-${var.environment}-query-api"
  retention_in_days = 14
}

resource "aws_iam_role" "lambda_query_api" {
  name = "${var.project_name}-${var.environment}-lambda-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Principal = { Service = "lambda.amazonaws.com" }
        Action    = "sts:AssumeRole"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "lambda_basic_execution" {
  role       = aws_iam_role.lambda_query_api.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

# Least-privilege read access to SSM Parameter Store SecureString secrets ($0/mo Standard tier)
resource "aws_iam_role_policy" "lambda_ssm_read" {
  name = "${var.project_name}-${var.environment}-ssm-read"
  role = aws_iam_role.lambda_query_api.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "ssm:GetParametersByPath",
          "ssm:GetParameter",
          "ssm:GetParameters"
        ]
        Resource = "arn:aws:ssm:${var.aws_region}:${data.aws_caller_identity.current.account_id}:parameter${local.ssm_param_prefix}/*"
      }
    ]
  })
}

resource "aws_lambda_function" "query_api" {
  function_name                  = "${var.project_name}-${var.environment}-query-api"
  role                           = aws_iam_role.lambda_query_api.arn
  package_type                   = "Image"
  image_uri                      = "${aws_ecr_repository.query_api.repository_url}:${var.query_api_image_tag}"
  memory_size                    = var.query_api_memory
  timeout                        = var.query_api_timeout
  reserved_concurrent_executions = var.query_api_reserved_concurrency
  architectures                  = ["x86_64"]

  environment {
    variables = {
      ENVIRONMENT               = var.environment
      SSM_PARAM_PREFIX          = local.ssm_param_prefix
      NEON_AUTH_BASE_URL        = var.neon_auth_base_url
      REQUIRE_AUTH              = var.neon_auth_base_url != "" ? "true" : "false"
      EMBEDDING_MODEL           = "text-embedding-3-small"
      CHAT_MODEL                = "gpt-4o-mini"
      MAX_ANSWER_TOKENS         = tostring(var.max_answer_tokens)
      RAG_RATE_LIMIT_HOURLY     = tostring(var.rag_rate_limit_hourly)
      RAG_RATE_LIMIT_DAILY      = tostring(var.rag_rate_limit_daily)
      RAG_GLOBAL_DAILY_LIMIT    = tostring(var.rag_global_daily_limit)
      SEARCH_RATE_LIMIT_HOURLY  = tostring(var.search_rate_limit_hourly)
      SEARCH_GLOBAL_DAILY_LIMIT = tostring(var.search_global_daily_limit)
      CORS_ORIGINS              = join(",", var.extra_cors_origins)
    }
  }

  depends_on = [
    aws_cloudwatch_log_group.query_api,
    aws_iam_role_policy_attachment.lambda_basic_execution,
    aws_iam_role_policy.lambda_ssm_read,
  ]

  # CI/CD (GitHub Actions) owns immutable image_uri rollouts after initial provisioning
  lifecycle {
    ignore_changes = [image_uri]
  }
}

# Function URL with RESPONSE_STREAM enables real-time SSE token streaming (/query/stream).
# Direct bypass attempts are blocked by X-Origin-Verify middleware in FastAPI.
resource "aws_lambda_function_url" "query_api" {
  function_name      = aws_lambda_function.query_api.function_name
  authorization_type = "NONE"
  invoke_mode        = "RESPONSE_STREAM"
}

# AWS Lambda Function URLs require both lambda:InvokeFunctionUrl (created by
# aws_lambda_function_url) and lambda:InvokeFunction permissions.
resource "aws_lambda_permission" "function_url_invoke" {
  statement_id             = "FunctionURLAllowPublicInvoke"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.query_api.function_name
  principal                = "*"
  invoked_via_function_url = true
}
