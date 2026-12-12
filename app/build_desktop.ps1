param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Restore-ProcessEnvironmentVariable {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [AllowNull()]$Value
    )

    if ($null -eq $Value) {
        Remove-Item -LiteralPath "Env:$Name" -ErrorAction SilentlyContinue
    } else {
        [Environment]::SetEnvironmentVariable($Name, $Value, "Process")
    }
}

function Get-FreeLocalPort {
    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    try {
        $listener.Start()
        return [int]$listener.LocalEndpoint.Port
    } finally {
        $listener.Stop()
    }
}

function Assert-LastExitCode {
    param([Parameter(Mandatory = $true)][string]$CommandName)

    if ($LASTEXITCODE -ne 0) {
        throw "$CommandName failed with exit code $LASTEXITCODE."
    }
}

$buildMutex = New-Object System.Threading.Mutex -ArgumentList @($false, "Local\GrainAnalysisDesktopBuild")
$mutexAcquired = $false
$stagingRunDir = $null
$desktopProcess = $null
$smokePort = $null
$previousFrontendDist = [Environment]::GetEnvironmentVariable("GRAIN_ANALYSIS_FRONTEND_DIST", "Process")
$previousViteApiUrl = [Environment]::GetEnvironmentVariable("VITE_API_URL", "Process")
$previousSmokePort = [Environment]::GetEnvironmentVariable("GRAIN_ANALYSIS_PORT", "Process")
$previousNoBrowser = [Environment]::GetEnvironmentVariable("GRAIN_ANALYSIS_NO_BROWSER", "Process")
$previousStorageDir = [Environment]::GetEnvironmentVariable("STORAGE_DIR", "Process")
$previousDatabaseUrl = [Environment]::GetEnvironmentVariable("DATABASE_URL", "Process")
$previousTemp = [Environment]::GetEnvironmentVariable("TEMP", "Process")
$previousTmp = [Environment]::GetEnvironmentVariable("TMP", "Process")

try {
    try {
        $mutexAcquired = $buildMutex.WaitOne(0, $false)
    } catch [System.Threading.AbandonedMutexException] {
        $mutexAcquired = $true
    }
    if (-not $mutexAcquired) {
        throw "Another GrainAnalysis desktop build is already running."
    }

    $modelDir = Join-Path $PSScriptRoot "backend\models\ecpn"
    $modelFiles = @("MLEEP-single.onnx", "MLEEP-multi.onnx")
    if (Test-Path -LiteralPath (Join-Path $modelDir "MLEEP-single.onnx.data") -PathType Leaf) {
        $modelFiles += "MLEEP-single.onnx.data"
    }
    foreach ($modelName in $modelFiles) {
        $modelFile = Get-Item -LiteralPath (Join-Path $modelDir $modelName) -ErrorAction SilentlyContinue
        if ($null -eq $modelFile -or $modelFile.Length -lt 1024) {
            throw "Missing ONNX model data: $modelName. Run git lfs pull to restore the model files."
        }
    }

    $frontendPath = Join-Path $PSScriptRoot "frontend"
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Push-Location $frontendPath
        try {
            npm ci
            Assert-LastExitCode "npm ci"
            $env:VITE_API_URL = "/"
            npm run build
            Assert-LastExitCode "npm run build"
        } finally {
            Restore-ProcessEnvironmentVariable -Name "VITE_API_URL" -Value $previousViteApiUrl
            Pop-Location
        }
    } elseif (Get-Command pnpm -ErrorAction SilentlyContinue) {
        Push-Location $frontendPath
        try {
            pnpm install --prefer-offline --lockfile=false
            Assert-LastExitCode "pnpm install"
            $env:VITE_API_URL = "/"
            pnpm run build
            Assert-LastExitCode "pnpm run build"
        } finally {
            Restore-ProcessEnvironmentVariable -Name "VITE_API_URL" -Value $previousViteApiUrl
            Pop-Location
        }
    } elseif (Get-Command docker -ErrorAction SilentlyContinue) {
        docker run --rm -v "${frontendPath}:/app" -w /app -e VITE_API_URL=/ node:22-alpine sh -lc "npm ci && npm run build"
        Assert-LastExitCode "Docker frontend build"
    } else {
        throw "Node.js/npm or Docker is required to build the frontend."
    }

    $frontendDist = Join-Path $frontendPath "dist"
    $frontendIndex = Join-Path $frontendDist "index.html"
    if (-not (Test-Path -LiteralPath $frontendIndex -PathType Leaf)) {
        throw "Frontend build did not produce index.html."
    }
    if (-not (Get-ChildItem -LiteralPath $frontendDist -Recurse -File -Filter "*.js" | Select-Object -First 1)) {
        throw "Frontend build did not produce a JavaScript bundle."
    }
    if (-not (Get-ChildItem -LiteralPath $frontendDist -Recurse -File -Filter "*.css" | Select-Object -First 1)) {
        throw "Frontend build did not produce a CSS bundle."
    }

    $stagingBase = Join-Path $PSScriptRoot ".build-staging"
    $stagingRunDir = Join-Path $stagingBase ([Guid]::NewGuid().ToString("N"))
    $stagingFrontend = Join-Path $stagingRunDir "frontend_dist"
    New-Item -ItemType Directory -Path $stagingFrontend -Force | Out-Null
    Get-ChildItem -LiteralPath $frontendDist -Force | Copy-Item -Destination $stagingFrontend -Recurse -Force

    $stagedIndex = Join-Path $stagingFrontend "index.html"
    if (-not (Test-Path -LiteralPath $stagedIndex -PathType Leaf)) {
        throw "Frontend staging snapshot does not contain index.html."
    }
    if (-not (Get-ChildItem -LiteralPath $stagingFrontend -Recurse -File -Filter "*.js" | Select-Object -First 1)) {
        throw "Frontend staging snapshot does not contain a JavaScript bundle."
    }
    if (-not (Get-ChildItem -LiteralPath $stagingFrontend -Recurse -File -Filter "*.css" | Select-Object -First 1)) {
        throw "Frontend staging snapshot does not contain a CSS bundle."
    }
    $env:GRAIN_ANALYSIS_FRONTEND_DIST = $stagingFrontend

    $venv = Join-Path $PSScriptRoot ".venv-desktop"
    if (-not (Test-Path -LiteralPath $venv)) {
        & $Python -m venv $venv
        Assert-LastExitCode "Python virtual environment creation"
    }
    $venvPython = Join-Path $venv "Scripts\python.exe"
    & $venvPython -m pip install --upgrade pip
    Assert-LastExitCode "pip upgrade"
    & $venvPython -m pip install -r requirements-desktop.txt pyinstaller
    Assert-LastExitCode "desktop dependency installation"
    & $venvPython -m PyInstaller --noconfirm --clean GrainAnalysis.spec
    Assert-LastExitCode "PyInstaller"

    $exe = Join-Path $PSScriptRoot "dist\GrainAnalysis.exe"
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw "PyInstaller did not produce GrainAnalysis.exe."
    }

    $smokePort = Get-FreeLocalPort
    $env:GRAIN_ANALYSIS_PORT = [string]$smokePort
    $env:GRAIN_ANALYSIS_NO_BROWSER = "1"
    $env:STORAGE_DIR = Join-Path $stagingRunDir "smoke_storage"
    $env:TEMP = $stagingRunDir
    $env:TMP = $stagingRunDir
    $env:DATABASE_URL = "sqlite:///" + (Join-Path $env:STORAGE_DIR "smoke.sqlite3").Replace('\', '/')
    $desktopProcess = Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
    $baseUrl = "http://127.0.0.1:$smokePort"
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    $healthResponse = $null
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($desktopProcess.HasExited) {
            throw "GrainAnalysis.exe exited before the health check completed (exit code $($desktopProcess.ExitCode))."
        }
        try {
            $candidate = Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/health" -TimeoutSec 5
            if ($candidate.StatusCode -eq 200) {
                $healthResponse = $candidate
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if ($null -eq $healthResponse) {
        throw "GrainAnalysis.exe did not become healthy within 120 seconds."
    }
    $healthPayload = $healthResponse.Content | ConvertFrom-Json
    if (-not $healthPayload.ok -or -not $healthPayload.sample_ready -or -not $healthPayload.model_ready) {
        throw "GrainAnalysis.exe is missing application resources: $($healthResponse.Content)"
    }

    $indexResponse = Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/" -TimeoutSec 15
    if ($indexResponse.StatusCode -ne 200 -or [string]::IsNullOrWhiteSpace($indexResponse.Content)) {
        throw "Frontend index response is empty or unsuccessful."
    }
    $indexContentType = [string]$indexResponse.Headers["Content-Type"]
    if (-not $indexContentType.StartsWith("text/html", [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Frontend index has unexpected MIME type '$indexContentType'."
    }

    $assetPattern = '(?i)(?:src|href)\s*=\s*["'']([^"'']+\.(?:js|css)(?:\?[^"'']*)?)["'']'
    $assetRefs = @([regex]::Matches($indexResponse.Content, $assetPattern) | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
    if ($assetRefs.Count -eq 0) {
        throw "Frontend index does not reference any JavaScript or CSS assets."
    }

    $baseUri = New-Object System.Uri("$baseUrl/")
    foreach ($assetRef in $assetRefs) {
        $assetUri = New-Object System.Uri($baseUri, $assetRef)
        $assetResponse = Invoke-WebRequest -UseBasicParsing -Uri $assetUri.AbsoluteUri -TimeoutSec 15
        if ($assetResponse.StatusCode -ne 200 -or $assetResponse.RawContentLength -le 0) {
            throw "Frontend asset '$assetRef' is empty or unsuccessful."
        }

        $extension = [System.IO.Path]::GetExtension($assetUri.AbsolutePath).ToLowerInvariant()
        $contentType = (([string]$assetResponse.Headers["Content-Type"]) -split ";", 2)[0].Trim().ToLowerInvariant()
        if ($extension -eq ".css" -and $contentType -ne "text/css") {
            throw "Frontend asset '$assetRef' has unexpected MIME type '$contentType'."
        }
        if ($extension -eq ".js" -and $contentType -notin @("application/javascript", "text/javascript", "application/x-javascript")) {
            throw "Frontend asset '$assetRef' has unexpected MIME type '$contentType'."
        }
    }

    $calibration = @{
        line = @{ x1 = 5; y1 = 5; x2 = 105; y2 = 5 }
        microns = 100
        removeCracks = $false
    } | ConvertTo-Json -Compress
    $sample = Invoke-RestMethod -Uri "$baseUrl/process-sample" -Method Post `
        -ContentType "application/json" -Body $calibration -TimeoutSec 180
    if ($sample.id -ne "sample" -or $sample.segmentation_source -notlike "*:onnx" -or -not $sample.variants.Count) {
        throw "GrainAnalysis.exe failed to segment the bundled sample with ONNX."
    }

    Write-Host "Built and smoke-tested: $exe"
    Get-Item -LiteralPath $exe | Select-Object FullName, Length, LastWriteTime
} finally {
    if ($null -ne $desktopProcess -and -not $desktopProcess.HasExited) {
        & taskkill.exe /PID $desktopProcess.Id /T /F | Out-Null
    }

    Restore-ProcessEnvironmentVariable -Name "GRAIN_ANALYSIS_FRONTEND_DIST" -Value $previousFrontendDist
    Restore-ProcessEnvironmentVariable -Name "VITE_API_URL" -Value $previousViteApiUrl
    Restore-ProcessEnvironmentVariable -Name "GRAIN_ANALYSIS_PORT" -Value $previousSmokePort
    Restore-ProcessEnvironmentVariable -Name "GRAIN_ANALYSIS_NO_BROWSER" -Value $previousNoBrowser
    Restore-ProcessEnvironmentVariable -Name "STORAGE_DIR" -Value $previousStorageDir
    Restore-ProcessEnvironmentVariable -Name "DATABASE_URL" -Value $previousDatabaseUrl
    Restore-ProcessEnvironmentVariable -Name "TEMP" -Value $previousTemp
    Restore-ProcessEnvironmentVariable -Name "TMP" -Value $previousTmp

    if ($null -ne $stagingRunDir -and (Test-Path -LiteralPath $stagingRunDir)) {
        $resolvedRunDir = (Resolve-Path -LiteralPath $stagingRunDir).ProviderPath
        $resolvedStagingBase = (Resolve-Path -LiteralPath $stagingBase).ProviderPath
        if ((Split-Path -Parent $resolvedRunDir) -eq $resolvedStagingBase) {
            Remove-Item -LiteralPath $resolvedRunDir -Recurse -Force
        }
    }
    if ($mutexAcquired) {
        $buildMutex.ReleaseMutex()
    }
    $buildMutex.Dispose()
}
