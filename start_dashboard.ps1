param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8501,
    [switch]$NoBrowser,
    [switch]$CheckOnly,
    [switch]$ForceInstall
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ProjectRoot ".venv"
$Python = Join-Path $VenvDir "Scripts\python.exe"
$Requirements = Join-Path $ProjectRoot "requirements.txt"
$App = Join-Path $ProjectRoot "app.py"
$Marker = Join-Path $VenvDir ".dashboard_requirements.sha256"
$Mirror = "https://pypi.tuna.tsinghua.edu.cn/simple"

function Write-Step {
    param([string]$Message)
    Write-Host "[Bigdata] $Message" -ForegroundColor Cyan
}

function Stop-WithError {
    param([string]$Message)
    Write-Host "[Bigdata] ERROR: $Message" -ForegroundColor Red
    exit 1
}

function Test-DashboardDependencies {
    & $Python -c "import streamlit, plotly, pandas" *> $null
    return $LASTEXITCODE -eq 0
}

$script:LastInstallExitCode = 0

function Invoke-PipInstall {
    param([bool]$ClearProxy)

    $proxyNames = @(
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "all_proxy"
    )
    $saved = @{}

    if ($ClearProxy) {
        foreach ($name in $proxyNames) {
            $saved[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
            [Environment]::SetEnvironmentVariable($name, $null, "Process")
        }
    }

    try {
        & $Python -m pip install `
            --disable-pip-version-check `
            -r $Requirements `
            -i $Mirror
        $script:LastInstallExitCode = $LASTEXITCODE
    }
    finally {
        if ($ClearProxy) {
            foreach ($name in $proxyNames) {
                [Environment]::SetEnvironmentVariable(
                    $name,
                    $saved[$name],
                    "Process"
                )
            }
        }
    }
}

function Test-PortAvailable {
    param([int]$CandidatePort)

    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new(
            [System.Net.IPAddress]::Loopback,
            $CandidatePort
        )
        $listener.Start()
        return $true
    }
    catch {
        return $false
    }
    finally {
        if ($null -ne $listener) {
            try { $listener.Stop() } catch { }
        }
    }
}

Set-Location -LiteralPath $ProjectRoot

if (-not (Test-Path -LiteralPath $Requirements)) {
    Stop-WithError "requirements.txt was not found in $ProjectRoot"
}
if (-not (Test-Path -LiteralPath $App)) {
    Stop-WithError "app.py was not found in $ProjectRoot"
}

if (-not (Test-Path -LiteralPath $Python)) {
    Write-Step "Creating virtual environment .venv ..."

    $created = $false
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher) {
        & $pyLauncher.Source -3.11 -m venv $VenvDir
        $created = ($LASTEXITCODE -eq 0) -and (Test-Path -LiteralPath $Python)
    }

    if (-not $created) {
        $systemPython = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $systemPython) {
            Stop-WithError "Python 3.11 was not found. Install Python 3.11 first."
        }
        & $systemPython.Source -m venv $VenvDir
        $created = ($LASTEXITCODE -eq 0) -and (Test-Path -LiteralPath $Python)
    }

    if (-not $created) {
        Stop-WithError "Failed to create the virtual environment .venv"
    }
}

$sha256 = [System.Security.Cryptography.SHA256]::Create()
try {
    $requirementsBytes = [System.IO.File]::ReadAllBytes($Requirements)
    $requirementsHash = (
        [System.BitConverter]::ToString(
            $sha256.ComputeHash($requirementsBytes)
        )
    ).Replace("-", "")
}
finally {
    $sha256.Dispose()
}
$savedHash = ""
if (Test-Path -LiteralPath $Marker) {
    $savedHash = (Get-Content -LiteralPath $Marker -Raw).Trim()
}

$needsInstall = (
    $ForceInstall -or
    $savedHash -ne $requirementsHash -or
    -not (Test-DashboardDependencies)
)

if ($needsInstall) {
    Write-Step "Installing dashboard dependencies. First run may take several minutes ..."
    Invoke-PipInstall $false

    if ($script:LastInstallExitCode -ne 0) {
        Write-Warning "Install failed with current proxy settings. Retrying without proxy ..."
        Invoke-PipInstall $true
    }

    if ($script:LastInstallExitCode -ne 0 -or -not (Test-DashboardDependencies)) {
        Stop-WithError (
            "Dependency installation failed. Run manually: " +
            "$Python -m pip install -r $Requirements"
        )
    }

    [System.IO.File]::WriteAllText(
        $Marker,
        $requirementsHash,
        [System.Text.Encoding]::ASCII
    )
}
else {
    Write-Step "Dependencies are ready."
}

$selectedPort = $Port
$lastPort = [Math]::Min($Port + 20, 65535)
while (
    $selectedPort -le $lastPort -and
    -not (Test-PortAvailable $selectedPort)
) {
    $selectedPort += 1
}

if ($selectedPort -gt $lastPort) {
    Stop-WithError "No free port was found from $Port to $lastPort."
}

$dashboardUrl = "http://localhost:$selectedPort"
if ($selectedPort -ne $Port) {
    Write-Warning "Port $Port is busy. Using port $selectedPort instead."
}

if ($CheckOnly) {
    Write-Step "Environment check passed."
    Write-Step "Dashboard URL would be: $dashboardUrl"
    exit 0
}

$env:PYTHONUTF8 = "1"
$headless = if ($NoBrowser) { "true" } else { "false" }

Write-Step "Dashboard URL: $dashboardUrl"
Write-Step "Keep this window open. Press Ctrl+C to stop the dashboard."

$streamlitArgs = @(
    "-m", "streamlit", "run", $App,
    "--server.address", "localhost",
    "--server.port", "$selectedPort",
    "--server.headless", $headless,
    "--browser.gatherUsageStats", "false"
)

& $Python @streamlitArgs
exit $LASTEXITCODE
