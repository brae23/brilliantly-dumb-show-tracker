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

resource "aws_lambda_function" "query_api" {
  function_name = "${var.project_name}-${var.environment}-query-api"
  role          = aws_iam_role.lambda_query_api.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.query_api.repository_url}:${var.query_api_image_tag}"
  memory_size   = var.query_api_memory
  timeout       = var.query_api_timeout
  architectures = ["x86_64"]

  environment {
    variables = {
      DATABASE_URL    = var.database_url
      OPENAI_API_KEY  = var.openai_api_key
      ADMIN_API_KEY   = var.admin_api_key
      EMBEDDING_MODEL = "text-embedding-3-small"
      CHAT_MODEL      = "gpt-4o-mini"
      CORS_ORIGINS    = join(",", var.extra_cors_origins)
    }
  }

  depends_on = [
    aws_cloudwatch_log_group.query_api,
    aws_iam_role_policy_attachment.lambda_basic_execution,
  ]
}

# Function URL with RESPONSE_STREAM enables real-time SSE token streaming (/query/stream)
resource "aws_lambda_function_url" "query_api" {
  function_name      = aws_lambda_function.query_api.function_name
  authorization_type = "NONE"
  invoke_mode        = "RESPONSE_STREAM"
}
