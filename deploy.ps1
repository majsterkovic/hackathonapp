# Ustawienia
$ECR_REGISTRY = "714038743086.dkr.ecr.eu-central-1.amazonaws.com"
$IMAGE_NAME = "backend"
$Env:AWS_REGION = "eu-central-1"
$Env:AWS_DEFAULT_REGION = "eu-central-1"
$Env:AWS_ACCESS_KEY_ID = "REDACTED"
$Env:AWS_SECRET_ACCESS_KEY = "REDACTED"
$Env:AWS_SESSION_TOKEN = "REDACTED"

# Generowanie numeru wersji na podstawie daty i czasu
$VERSION = Get-Date -Format "yyyyMMdd.HHmm"

Write-Host "Rozpoczynam proces deploymentu..."
Write-Host "Numer wersji: $VERSION"

# 1. Logowanie do AWS ECR
Write-Host "Logowanie do AWS ECR..."
aws ecr get-login-password --region $Env:AWS_REGION | docker login --username AWS --password-stdin $ECR_REGISTRY
if ($LASTEXITCODE -ne 0) {
    Write-Host "Blad: Logowanie do ECR nie powiodlo sie"
    exit 1
}

# 2. Budowanie obrazu
Write-Host "Budowanie obrazu Dockera..."
docker build -t $IMAGE_NAME .
if ($LASTEXITCODE -ne 0) {
    Write-Host "Blad: Budowanie obrazu nie powiodlo sie"
    exit 1
}

# 3. Tagowanie obrazu
Write-Host "Tagowanie obrazu..."
docker tag "${IMAGE_NAME}:latest" "${ECR_REGISTRY}/${IMAGE_NAME}:${VERSION}"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Blad: Tagowanie obrazu nie powiodlo sie"
    exit 1
}

# 4. Push obrazu do ECR
Write-Host "Wysylanie obrazu do ECR..."
docker push "${ECR_REGISTRY}/${IMAGE_NAME}:${VERSION}"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Blad: Push obrazu nie powiodl sie"
    exit 1
}

Write-Host "Deployment zakonczony sukcesem!"
Write-Host "Wdrozona wersja: $VERSION"
Write-Host "Obraz dostepny pod: $ECR_REGISTRY/${IMAGE_NAME}:{$VERSION}"