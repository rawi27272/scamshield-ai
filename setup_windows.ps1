# ScamShield AI setup for Windows 10/11.
# No credentials, no paid services and no system-wide execution-policy changes.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host $Message -ForegroundColor Cyan
}

function Refresh-Path {
    $machinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = $machinePath + ';' + $userPath + ';' + $env:Path
}

function Find-Python312 {
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:ProgramFiles\Python312\python.exe",
        "$env:SystemDrive\Python312\python.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            & $candidate -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else 1)' 2>$null
            if ($LASTEXITCODE -eq 0) { return $candidate }
        }
    }
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        # py.exe can be older than Python, which is why we explicitly select 3.12.
        try {
            $pythonPath = & $launcher.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0 -and $pythonPath -and (Test-Path -LiteralPath $pythonPath)) {
                return [string]$pythonPath
            }
        } catch {
            # Launcher exists, but the requested Python may not yet be installed.
        }
    }
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notmatch '\\WindowsApps\\') {
        & $cmd.Source -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else 1)' 2>$null
        if ($LASTEXITCODE -eq 0) { return $cmd.Source }
    }
    return $null
}

function Run-Checked {
    param([Parameter(Mandatory=$true)][string]$Program,
          [Parameter(Mandatory=$true)][string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE. See the output above."
    }
}

function Install-WithWinget([string]$PackageId, [bool]$UserScope) {
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "Windows Package Manager (winget) is unavailable. Install/update App Installer from the Microsoft Store, then rerun Setup_Windows.cmd. Alternatively install Python 3.12 from https://www.python.org/downloads/ and Git from https://git-scm.com/download/win."
    }
    $argsList = @('install', '--id', $PackageId, '--exact', '--source', 'winget', '--accept-package-agreements', '--accept-source-agreements')
    if ($UserScope) { $argsList += @('--scope', 'user') }
    Run-Checked -Program $winget.Source -Arguments $argsList
    Refresh-Path
}

try {
    Write-Step '1/6 Checking Python 3.12'
    $python = Find-Python312
    if (-not $python) {
        Write-Host 'Python 3.12 was not found. Installing through Windows Package Manager...'
        Install-WithWinget -PackageId 'Python.Python.3.12' -UserScope $true
        $python = Find-Python312
    }
    if (-not $python) { throw 'Python 3.12 was installed but could not be located. Close this window and rerun Setup_Windows.cmd.' }
    Run-Checked -Program $python -Arguments @('--version')

    Write-Step '2/6 Checking Git'
    $git = Get-Command git.exe -ErrorAction SilentlyContinue
    if (-not $git) {
        $gitPaths = @("$env:ProgramFiles\Git\cmd\git.exe", "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe")
        foreach ($path in $gitPaths) {
            if (Test-Path -LiteralPath $path) {
                $env:Path = (Split-Path -Parent $path) + ';' + $env:Path
                $git = Get-Command git.exe -ErrorAction SilentlyContinue
                break
            }
        }
    }
    if (-not $git) {
        try {
            Write-Host 'Git was not found. Installing through Windows Package Manager...'
            Install-WithWinget -PackageId 'Git.Git' -UserScope $false
            $git = Get-Command git.exe -ErrorAction SilentlyContinue
            if (-not $git) { Write-Warning 'Git may require a new terminal after installation. Git is not needed to run ScamShield locally.' }
        } catch {
            Write-Warning "Git installation could not complete: $($_.Exception.Message)"
            Write-Warning 'Continue with the local app. Install Git manually before uploading to GitHub.'
        }
    }
    if ($git) { Run-Checked -Program $git.Source -Arguments @('--version') }

    Write-Step '3/6 Creating the project-specific virtual environment'
    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPython)) {
        Run-Checked -Program $python -Arguments @('-m','venv','.venv')
    }
    & $venvPython -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else 1)'
    if ($LASTEXITCODE -ne 0) { throw 'Existing .venv has an incompatible Python version. Rename .venv, then rerun setup.' }

    Write-Step '4/6 Installing and checking Python packages'
    Run-Checked -Program $venvPython -Arguments @('-m','pip','install','--upgrade','pip')
    Run-Checked -Program $venvPython -Arguments @('-m','pip','install','-r','requirements.txt')
    Run-Checked -Program $venvPython -Arguments @('-m','pip','check')

    Write-Step '5/6 Training the models and running automated tests'
    Run-Checked -Program $venvPython -Arguments @('-m','unittest','discover','-s','tests','-v')

    Write-Step '6/6 Starting ScamShield AI'
    Write-Host 'All required application dependencies and tests passed.' -ForegroundColor Green
    Write-Host 'App: http://127.0.0.1:8501'
    Write-Host 'Keep this terminal open while using the app. Press Ctrl+C to stop.'
    Write-Host 'Next time, double-click Run_ScamShield.cmd.'
    Run-Checked -Program $venvPython -Arguments @('-m','streamlit','run','app.py','--server.address','127.0.0.1','--server.port','8501','--server.headless','false')
    exit 0
} catch {
    Write-Host ""
    Write-Host "Setup stopped: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
