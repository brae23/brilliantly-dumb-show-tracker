# Production Deployment Guide (Cloudflare Pages + AWS Lambda + SSM)

Provisions a hardened, near-zero-cost (~\$0–\$1/mo) production stack:
- **Frontend & Edge Proxy (Cloudflare Pages — \$0/mo):** Hosts `apps/web` (Astro SSG) with automatic Git deploys, unlimited static bandwidth, custom domain TLS, security headers (`apps/web/public/_headers`), and a Pages Function (`apps/web/functions/api/[[path]].ts`) that streams `/api/*` straight to AWS Lambda while injecting `X-Origin-Verify` and forwarding `CF-Connecting-IP`.
- **Backend (AWS Lambda + ECR — ~\$0–\$1/mo):** ECR Container Image + **AWS Lambda** (`512 MB`, `reserved_concurrent_executions = 10`, AWS Lambda Web Adapter) + **Function URL (`RESPONSE_STREAM`)** running `services/query_api/` with native SSE token streaming.
- **Zero-Cost Secrets (AWS SSM Parameter Store — \$0/mo):** All 4 runtime secrets (`database-url`, `openai-api-key`, `origin-verify-secret`, `ip-hash-secret`) live in SSM `SecureString` and are loaded once on Lambda cold start — **zero secrets in Terraform state or `terraform.tfvars`**. Admin access is enforced via Neon Auth JWT + `neon_auth."user".role = 'admin'` (no static admin key).

---

## Prerequisites
1. AWS CLI configured (`aws configure` or SSO profile).
2. Docker Desktop running.
3. Terraform >= 1.6 (`winget install Hashicorp.Terraform`).
4. Cloudflare account with your domain.

---

## Part 1: Deploy Backend on AWS (SSM + ECR + Lambda)

### 1. Store Runtime Secrets in AWS SSM Parameter Store (\$0/mo)
Generate two random secrets for `origin-verify-secret` and `ip-hash-secret`, then store all 4 parameters under `/bds-rag/prod/`:

```powershell
$REGION = "us-east-2"
$ORIGIN_SECRET = [Convert]::ToHexString((1..32 | ForEach-Object { Get-Random -Maximum 256 }) -as [byte[]])
$IP_PEPPER     = [Convert]::ToHexString((1..32 | ForEach-Object { Get-Random -Maximum 256 }) -as [byte[]])

# Print $ORIGIN_SECRET so you can paste it into Cloudflare Pages Secrets in Part 2
Write-Host "Save ORIGIN_VERIFY_SECRET for Cloudflare Pages:" $ORIGIN_SECRET

aws ssm put-parameter --region $REGION --name "/bds-rag/prod/database-url"         --type SecureString --overwrite --value "postgresql://..."
aws ssm put-parameter --region $REGION --name "/bds-rag/prod/openai-api-key"       --type SecureString --overwrite --value "sk-..."
aws ssm put-parameter --region $REGION --name "/bds-rag/prod/origin-verify-secret" --type SecureString --overwrite --value $ORIGIN_SECRET
aws ssm put-parameter --region $REGION --name "/bds-rag/prod/ip-hash-secret"       --type SecureString --overwrite --value $IP_PEPPER
```

### 2. Create ECR Repository First
```powershell
cd infrastructure
Copy-Item terraform.tfvars.example terraform.tfvars

terraform init
terraform apply -target=aws_ecr_repository.query_api -target=aws_ecr_lifecycle_policy.query_api
```

### 3. Build & Push `services/query_api` Docker Image to ECR
```powershell
$ECR_URL = terraform -chdir=infrastructure output -raw ecr_repository_url
$REGION  = "us-east-2"

aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $ECR_URL
docker build --provenance=false -t "${ECR_URL}:latest" services/query_api
docker push "${ECR_URL}:latest"
```

### 4. Provision Lambda Function + Function URL
```powershell
terraform -chdir=infrastructure apply
terraform -chdir=infrastructure output -raw lambda_function_url
```
Copy the `lambda_function_url` output (e.g. `https://<id>.lambda-url.us-east-2.on.aws/`) for Part 2.

---

## Part 2: Deploy Frontend on Cloudflare Pages (\$0/mo)

1. In the **Cloudflare Dashboard**, go to **Workers & Pages → Create → Pages → Connect to Git**.
2. Select `brae23/brilliantly-dumb-show-tracker` (`main` branch).
3. Configure **Build settings**:
   - **Framework preset:** `Astro`
   - **Root directory:** `apps/web`
   - **Build command:** `npm run build`
   - **Build output directory:** `dist`
4. Add **Environment Variables & Secrets** (under **Settings → Variables and Secrets** for **Production**):
   - `PUBLIC_API_URL` (Plaintext): `/api`
   - `PUBLIC_NEON_AUTH_URL` (Plaintext): `https://ep-red-bird-bd3qkkl6.neonauth.c-8.us-east-2.aws.neon.tech/neondb/auth`
   - `LAMBDA_API_URL` (Secret): the `lambda_function_url` from Step 4 (no trailing slash needed; handled automatically)
   - `ORIGIN_VERIFY_SECRET` (Secret): the exact `$ORIGIN_SECRET` stored in SSM `/bds-rag/prod/origin-verify-secret`
   - *(Optional)* `NODE_VERSION` (Plaintext): `20`
5. Click **Save and Deploy**. Every future push to `main` automatically rebuilds and deploys `apps/web` + the `/api/*` proxy Function.
6. Attach your custom domain under **Custom domains → Set up a custom domain** (Cloudflare automatically configures DNS + TLS).

### Part 3: Production Google & GitHub OAuth Apps (Neon Console → Auth)
Neon Auth is provisioned on your `production` branch with `https://bdsarchive.com` and `https://www.bdsarchive.com` already allowlisted as trusted domains. Before public launch, configure your own OAuth credentials in **Neon Console → Project → `production` branch → Auth → OAuth Providers**:
- **Google OAuth:** Create a Web OAuth Client in Google Cloud Console with Authorized Redirect URI:
  `https://ep-red-bird-bd3qkkl6.neonauth.c-8.us-east-2.aws.neon.tech/neondb/auth/callback/google`
  *(Neon's built-in shared Google credentials work for immediate testing; swap in your own for production.)*
- **GitHub OAuth:** Create an OAuth App in GitHub Settings → Developer Settings → OAuth Apps with Authorization Callback URL:
  `https://ep-red-bird-bd3qkkl6.neonauth.c-8.us-east-2.aws.neon.tech/neondb/auth/callback/github`
  and paste the Client ID + Secret into Neon Auth.

### Recommended Free Edge WAF Rule (Cloudflare Dashboard)
Under your domain → **Security → WAF → Rate limiting rules**, add one free rule:
- **Match:** `URI Path` starts with `/api/`
- **Rate:** e.g., `30 requests per 10 seconds` per IP
- **Action:** `Block` (drops floods at the Cloudflare edge before invoking AWS Lambda).
