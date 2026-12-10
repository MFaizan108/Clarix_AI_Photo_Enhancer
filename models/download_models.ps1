<#
.SYNOPSIS
  Downloads local ONNX AI models for Clarix - AI Photo Enhancer.
.DESCRIPTION
  Downloads `realesr-general-x4v3.onnx` (~4.6 MB) into `models/`.
  Pass `-IncludeFaceModel` to also download `gfpgan_1.4_w16.onnx` (~162 MB) for 100% offline Face Enhance.
  Note: Clarix also automatically falls back to verified Hugging Face CDN URLs if models are not present locally.
.EXAMPLE
  .\models\download_models.ps1
  .\models\download_models.ps1 -IncludeFaceModel
#>
param(
  [switch]$IncludeFaceModel
)

$ErrorActionPreference = 'Stop'
$ModelsDir = Split-Path -Parent $MyInvocation.MyCommand.Path

function Download-WithFallback {
  param(
    [string]$OutputPath,
    [string[]]$Urls,
    [string]$Label
  )

  if (Test-Path $OutputPath) {
    $sizeMB = [math]::Round((Get-Item $OutputPath).Length / 1MB, 2)
    if ($sizeMB -gt 0.5) {
      Write-Host "[OK] $Label already exists ($sizeMB MB): $OutputPath" -ForegroundColor Green
      return
    }
  }

  foreach ($url in $Urls) {
    try {
      Write-Host "[Downloading] $Label from $url ..." -ForegroundColor Cyan
      Invoke-WebRequest -Uri $url -OutFile $OutputPath -UseBasicParsing
      $sizeMB = [math]::Round((Get-Item $OutputPath).Length / 1MB, 2)
      if ($sizeMB -gt 0.5) {
        Write-Host "[Done] Saved $Label ($sizeMB MB) -> $OutputPath" -ForegroundColor Green
        return
      }
      Remove-Item $OutputPath -Force -ErrorAction SilentlyContinue
    } catch {
      Write-Host "[Warn] Mirror failed: $($_.Exception.Message)" -ForegroundColor Yellow
      Remove-Item $OutputPath -Force -ErrorAction SilentlyContinue
    }
  }

  throw "All mirrors failed for $Label."
}

# 1. Real-ESRGAN General x4v3 (~4.64 MB) - fits cleanly under Cloudflare Pages (25MB) & GitHub (100MB) limits
Download-WithFallback `
  -Label "Real-ESRGAN General x4v3" `
  -OutputPath (Join-Path $ModelsDir "realesr-general-x4v3.onnx") `
  -Urls @(
    "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx",
    "https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx",
    "https://huggingface.co/momoapps/optimix-models/resolve/main/realesr-general-x4v3.onnx"
  )

# 2. Optional: GFPGAN v1.4 FP16 (~162 MB) for fully offline Face & Portrait Enhance
if ($IncludeFaceModel) {
  Download-WithFallback `
    -Label "GFPGAN v1.4 (FP16 Browser)" `
    -OutputPath (Join-Path $ModelsDir "gfpgan_1.4_w16.onnx") `
    -Urls @(
      "https://huggingface.co/openpixels-app/browser-models/resolve/main/gfpgan_1.4_w16.onnx",
      "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx"
    )
} else {
  Write-Host "[Tip] Face Enhance (GFPGAN v1.4, ~162 MB) downloads lazily via CDN in the browser." -ForegroundColor Gray
  Write-Host "      Run '.\models\download_models.ps1 -IncludeFaceModel' if you want it locally too." -ForegroundColor Gray
}
