variable "project_name" {
  description = "Short slug used to prefix all AWS resource names."
  type        = string
  default     = "bds-rag"
}

variable "environment" {
  description = "Deployment environment (e.g., prod, staging)."
  type        = string
  default     = "prod"
}

variable "aws_region" {
  description = "AWS region for ECR, Lambda, SSM, and S3."
  type        = string
  default     = "us-east-2"
}

variable "query_api_image_tag" {
  description = "Docker image tag pushed to ECR for services/query_api."
  type        = string
  default     = "latest"
}

variable "query_api_memory" {
  description = "Lambda memory allocation in MB."
  type        = number
  default     = 512
}

variable "query_api_timeout" {
  description = "Lambda timeout in seconds (60s covers SSE RAG streaming cleanly)."
  type        = number
  default     = 60
}

variable "query_api_reserved_concurrency" {
  description = "Hard cap on concurrent Lambda executions to protect Neon & OpenAI from floods."
  type        = number
  default     = 10
}

variable "origin_verify_secret" {
  description = "High-entropy shared header value injected by CloudFront (X-Origin-Verify) and verified by Lambda via SSM. Leave empty only during initial dev testing."
  type        = string
  sensitive   = true
  default     = ""
}

variable "max_answer_tokens" {
  type    = number
  default = 350
}

variable "rag_rate_limit_hourly" {
  type    = number
  default = 10
}

variable "rag_rate_limit_daily" {
  type    = number
  default = 30
}

variable "rag_global_daily_limit" {
  type    = number
  default = 1000
}

variable "search_rate_limit_hourly" {
  type    = number
  default = 60
}

variable "search_global_daily_limit" {
  type    = number
  default = 5000
}

variable "extra_cors_origins" {
  description = "Additional CORS origins allowed by query_api (empty in prod because CloudFront serves /api/* same-origin)."
  type        = list(string)
  default     = []
}
