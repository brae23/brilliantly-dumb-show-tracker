# AWS Deployment Guide (Serverless Lambda + SSM + S3 + CloudFront)

Provisions a hardened, near-zero-cost (~$0–$2/mo under <150k req/mo) production stack:
- **Frontend:** Private S3 bucket + CloudFront Distribution (OAC) serving `apps/web/dist/` over HTTPS, with security headers (HSTS, CSP, `nosniff`, `X-Frame-Options: DENY`) and `/admin` → `/admin/index.html` rewrite.
- **Backend:** ECR Container Image + **AWS Lambda** (`512 MB`, `reserved_concurrent_executions = 10`, AWS Lambda Web Adapter) + **Function URL (`RESPONSE_STREAM`)** running `services/query_api/` with native SSE token streaming.
- **Origin Protection:** CloudFront injects `X-Origin-Verify` and `CloudFront-Viewer-Address`; Lambda rejects direct Function URL bypasses (`403`) and derives rate-limit hashes via HMAC-SHA256 from `CloudFront-Viewer-Address`.
- **Zero-Cost Secrets:** All runtime secrets (`database-url`, `openai-api-key`, `admin-api-key`, `origin-verify-secret`, `ip-hash-secret`) are stored in **AWS SSM Parameter Store `SecureString`** (Standard tier = \$0/mo) and loaded once on Lambda cold start — never stored in Terraform state.

---

## Prerequisites
1. AWS CLI configured (`aws configure` or SSO profile).
2. Docker Desktop running.
3. Terraform >= 1.6 (`winget install Hashicorp.Terraform`).

---

## 1. Store Runtime Secrets in AWS SSM Parameter Store (\$0/mo)
Generate two random secrets for `origin-verify-secret` and `ip-hash-secret`, then store all 5 parameters under `/bds-rag/prod/`:

```powershell
$REGION = "us-east-2"
$ORIGIN_SECRET = [Convert]::ToHexString((1..32 | ForEach-Object { Get-Random -Maximum 256 }) -as [byte[]])
$IP_PEPPER     = [Convert]::ToHexString((1..32 | ForEach-Object { Get-Random -Maximum 256 }) -as [byte[]])

aws ssm put-parameter --region $REGION --name "/bds-rag/prod/database-url"         --type SecureString --overwrite --value "postgresql://..."
aws ssm put-parameter --region $REGION --name "/bds-rag/prod/openai-api-key"       --type SecureString --overwrite --value "sk-..."
aws ssm put-parameter --region $REGION --name "/bds-rag/prod/admin-api-key"        --type SecureString --overwrite --value "your-strong-admin-secret"
aws ssm put-parameter --region $REGION --name "/bds-rag/prod/origin-verify-secret" --type SecureString --overwrite --value $ORIGIN_SECRET
aws ssm put-parameter --region $REGION --name "/bds-rag/prod/ip-hash-secret"       --type SecureString --overwrite --value $IP_PEPPER
```
Copy `$ORIGIN_SECRET` into `origin_verify_secret` in your local `infrastructure/terraform.tfvars` (gitignored).

---

## 2. Create ECR Repository First
```powershell
cd infrastructure
Copy-Item terraform.tfvars.example terraform.tfvars
# Set origin_verify_secret in terraform.tfvars

terraform init
terraform apply -target=aws_ecr_repository.query_api -target=aws_ecr_lifecycle_policy.query_api
```

---

## 3. Build & Push `services/query_api` Docker Image to ECR
```powershell
$ECR_URL = terraform -chdir=infrastructure output -raw ecr_repository_url
$REGION  = "us-east-2"

aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $ECR_URL
docker build --provenance=false -t "${ECR_URL}:latest" services/query_api
docker push "${ECR_URL}:latest"
```

---

## 4. Provision Lambda + S3 + CloudFront
```powershell
terraform -chdir=infrastructure apply
```

---

## 5. Build & Deploy `apps/web` to S3 + CloudFront
```powershell
$BUCKET  = terraform -chdir=infrastructure output -raw frontend_s3_bucket
$DIST_ID = terraform -chdir=infrastructure output -raw cloudfront_distribution_id

Set-Location apps/web
$env:PUBLIC_API_URL = "/api"
npm run build

aws s3 sync dist/ "s3://${BUCKET}/" --delete
aws cloudfront create-invalidation --distribution-id $DIST_ID --paths "/*"
```

Open the live HTTPS site printed by:
```powershell
terraform -chdir=infrastructure output -raw cloudfront_url
```
