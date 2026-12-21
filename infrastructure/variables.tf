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
  description = "AWS region for ECR, Lambda, and S3."
  type        = string
  default     = "us-east-2"
}

variable "query_api_image_tag" {
  description = "Docker image tag pushed to ECR for services/query_api."
  type        = string
  default     = "latest"
}

variable "query_api_memory" {
  description = "Lambda memory allocation in MB (512 MB gives fast cold starts & low cost)."
  type        = number
  default     = 512
}

variable "query_api_timeout" {
  description = "Lambda timeout in seconds (60s covers SSE RAG streaming cleanly)."
  type        = number
  default     = 60
}

variable "database_url" {
  description = "Neon PostgreSQL pooled DATABASE_URL."
  type        = string
  sensitive   = true
}

variable "openai_api_key" {
  description = "OpenAI API key for embeddings and gpt-4o-mini RAG answers."
  type        = string
  sensitive   = true
}

variable "admin_api_key" {
  description = "Admin key guarding /admin/corrections and PATCH /chunks/{id}/speaker."
  type        = string
  sensitive   = true
}

variable "extra_cors_origins" {
  description = "Additional CORS origins allowed by query_api (CloudFront URL is added automatically)."
  type        = list(string)
  default     = ["http://localhost:4321"]
}
