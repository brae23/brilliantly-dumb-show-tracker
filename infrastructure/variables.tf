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
  description = "AWS region for ECR, Lambda, and SSM."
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
  description = "Hard cap on concurrent Lambda executions (-1 = unreserved; required when AWS account quota is 10)."
  type        = number
  default     = -1
}

variable "neon_auth_base_url" {
  description = "Neon Auth (Managed Better Auth) base URL for JWT verification (set in terraform.tfvars)."
  type        = string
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
  description = "Additional CORS origins allowed by query_api (empty in prod because Cloudflare Pages proxies /api/* same-origin)."
  type        = list(string)
  default     = []
}

variable "github_repository" {
  description = "GitHub owner/repo allowed to assume the OIDC deploy role from refs/heads/main."
  type        = string
  default     = "brae23/brilliantly-dumb-show-tracker"
}

variable "github_oidc_immutable_sub" {
  description = "Exact GitHub OIDC sub claim with immutable owner/repo IDs (e.g. repo:owner@id/repo@id:ref:refs/heads/main)."
  type        = string
  default     = "repo:brae23@65835722/brilliantly-dumb-show-tracker@1318479558:ref:refs/heads/main"
}
