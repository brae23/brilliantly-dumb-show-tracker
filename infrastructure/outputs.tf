output "ecr_repository_url" {
  description = "ECR repository URL for services/query_api Docker images"
  value       = aws_ecr_repository.query_api.repository_url
}

output "lambda_function_name" {
  value = aws_lambda_function.query_api.function_name
}

output "lambda_function_url" {
  description = "Direct HTTPS Lambda Function URL — set this as LAMBDA_API_URL in Cloudflare Pages secrets"
  value       = aws_lambda_function_url.query_api.function_url
}

output "github_deploy_role_arn" {
  description = "IAM Role ARN for GitHub Actions OIDC — store as GitHub repository secret AWS_DEPLOY_ROLE_ARN"
  value       = aws_iam_role.github_actions_deploy.arn
}
