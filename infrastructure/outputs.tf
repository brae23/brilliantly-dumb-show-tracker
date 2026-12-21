output "cloudfront_url" {
  description = "Public HTTPS URL for the Astro frontend (also proxies /api/* to Lambda)"
  value       = "https://${aws_cloudfront_distribution.web.domain_name}"
}

output "cloudfront_distribution_id" {
  description = "CloudFront distribution ID for cache invalidation after S3 sync"
  value       = aws_cloudfront_distribution.web.id
}

output "frontend_s3_bucket" {
  description = "Private S3 bucket hosting apps/web/dist/"
  value       = aws_s3_bucket.frontend.bucket
}

output "ecr_repository_url" {
  description = "ECR repository URL for services/query_api Docker images"
  value       = aws_ecr_repository.query_api.repository_url
}

output "lambda_function_name" {
  value = aws_lambda_function.query_api.function_name
}

output "lambda_function_url" {
  description = "Direct HTTPS Lambda Function URL (frontend uses cloudfront_url/api)"
  value       = aws_lambda_function_url.query_api.function_url
}
