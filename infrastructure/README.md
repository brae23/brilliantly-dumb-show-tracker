# AWS Deployment Guide (Serverless Lambda + S3 + CloudFront)

Provisions a near-zero-cost (~$0–$2/mo under <150k req/mo) production stack:
- **Frontend:** Private S3 bucket + CloudFront Distribution (OAC) serving `apps/web/dist/` over HTTPS, with `/admin` → `/admin/index.html` rewrite.
- **Backend:** ECR Container Image + **AWS Lambda** (`512 MB`, AWS Lambda Web Adapter) + **Function URL (`RESPONSE_STREAM`)** running `services/query_api/` with native SSE token streaming.
- **Unified HTTPS Routing:** CloudFront proxies `/api/*` → Lambda Function URL (stripping `/api`), so the Astro frontend calls `PUBLIC_API_URL=/api` on the exact same HTTPS origin with zero CORS or mixed-content issues.

---

## Prerequisites
1. AWS CLI configured (`aws configure` or SSO profile).
2. Docker Desktop running.
3. Terraform >= 1.6 (`winget install Hashicorp.Terraform`).

---

## 1. Create ECR Repository First
```powershell
cd infrastructure
Copy-Item terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your Neon DATABASE_URL, OPENAI_API_KEY, and ADMIN_API_KEY

terraform init
terraform apply -target=aws_ecr_repository.query_api -target=aws_ecr_lifecycle_policy.query_api
```

---

## 2. Build & Push `services/query_api` Docker Image to ECR
```powershell
$ECR_URL = terraform -chdir=infrastructure output -raw ecr_repository_url
$REGION  = "us-east-2"

aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $ECR_URL
docker build --provenance=false -t "${ECR_URL}:latest" services/query_api
docker push "${ECR_URL}:latest"
```
*(Note: `--provenance=false` ensures Docker builds a single-arch manifest compatible with AWS Lambda.)*

---

## 3. Provision Lambda + S3 + CloudFront
```powershell
terraform -chdir=infrastructure apply
```

---

## 4. Build & Deploy `apps/web` to S3 + CloudFront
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

### Updating `query_api` Later
After pushing a new image to ECR, update Lambda in one command:
```powershell
$ECR_URL = terraform -chdir=infrastructure output -raw ecr_repository_url
$FN_NAME = terraform -chdir=infrastructure output -raw lambda_function_name
aws lambda update-function-code --region us-east-2 --function-name $FN_NAME --image-uri "${ECR_URL}:latest"
```
