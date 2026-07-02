param(
  [Parameter(Mandatory=$true)][string]$InstallRoot,
  [switch]$Repair
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
# Normalise the setup path defensively. Older setup builds could pass a trailing quote
# when the source directory ended in a backslash.
$InstallRoot = $InstallRoot.Trim().Trim([char]34).TrimEnd('\','/')
if (-not (Test-Path -LiteralPath $InstallRoot -PathType Container)) {
  throw "Install folder does not exist: $InstallRoot"
}
$InstallRoot = (Resolve-Path -LiteralPath $InstallRoot).Path
$DataRoot = Join-Path $env:LOCALAPPDATA 'B93\ToriiLocal'
$LogRoot = Join-Path $DataRoot 'logs'
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$LogPath = Join-Path $LogRoot 'install.log'
$PipLogPath = Join-Path $LogRoot 'pip-install.log'
$OllamaInstallProcess = $null

function Write-Stage {
  param([Parameter(Mandatory=$true)][int]$Percent,[Parameter(Mandatory=$true)][string]$Message)
  Write-Host ("B93PROGRESS:{0}|{1}" -f ([Math]::Max(0,[Math]::Min(100,$Percent))), $Message)
}

Start-Transcript -Path $LogPath -Append | Out-Null

function Invoke-Checked {
  param([Parameter(Mandatory=$true)][string]$FilePath,[Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
  $displayArguments = @($Arguments | ForEach-Object {
    $value = [string]$_
    if ($value -match '[\s"]') { '"' + ($value -replace '"','\"') + '"' } else { $value }
  })
  Write-Host ("> {0} {1}" -f $FilePath, ($displayArguments -join ' '))
  $previousPreference = $ErrorActionPreference
  $exitCode = 1
  try {
    # PowerShell 5.1 can turn a native program's stderr into terminating error
    # records when ErrorActionPreference is Stop. Merge both streams so pip's
    # real package error remains visible in the installer and transcript.
    $ErrorActionPreference = 'Continue'
    & $FilePath @Arguments 2>&1 | ForEach-Object { Write-Host ([string]$_) }
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $previousPreference
  }
  if ($null -eq $exitCode -or $exitCode -ne 0) { throw "$FilePath failed with exit code $exitCode" }
  Write-Host ("[OK] {0}" -f $FilePath)
}

function Invoke-DownloadWithRetry {
  param(
    [Parameter(Mandatory=$true)][string]$Uri,
    [Parameter(Mandatory=$true)][string]$OutFile,
    [int]$Attempts = 4
  )
  $parent = Split-Path -Parent $OutFile
  if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
  for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
    try {
      Remove-Item -LiteralPath $OutFile -Force -ErrorAction SilentlyContinue
      Write-Host ("> Download {0} (attempt {1}/{2})" -f $Uri, $attempt, $Attempts)
      Invoke-WebRequest -UseBasicParsing -Uri $Uri -OutFile $OutFile -TimeoutSec 180
      if (-not (Test-Path -LiteralPath $OutFile -PathType Leaf) -or (Get-Item -LiteralPath $OutFile).Length -lt 1024) {
        throw 'The downloaded file was empty or incomplete.'
      }
      Write-Host ("[OK] Downloaded {0:N1} MB" -f ((Get-Item -LiteralPath $OutFile).Length / 1MB))
      return
    } catch {
      if ($attempt -ge $Attempts) { throw }
      Write-Warning ("Download failed: {0}. Retrying..." -f $_.Exception.Message)
      Start-Sleep -Seconds ([Math]::Min(12, 2 * $attempt))
    }
  }
}

function Invoke-PipInstall {
  param(
    [Parameter(Mandatory=$true)][string[]]$Arguments,
    [int]$Attempts = 3
  )
  $allArguments = @('-u','-m','pip','--log',$PipLogPath,'install','--disable-pip-version-check','--progress-bar','off','--retries','8','--timeout','120','--prefer-binary') + $Arguments
  for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
    try {
      Invoke-Checked -FilePath $venvPython -Arguments $allArguments
      return
    } catch {
      if ($attempt -ge $Attempts) {
        Write-Host ("Detailed pip log: {0}" -f $PipLogPath)
        throw
      }
      Write-Warning ("Package installation attempt {0}/{1} failed. Retrying after clearing temporary downloads..." -f $attempt, $Attempts)
      try {
        $savedPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        & $venvPython -m pip cache purge 2>&1 | ForEach-Object { Write-Host ([string]$_) }
      } catch {} finally { $ErrorActionPreference = $savedPreference }
      Start-Sleep -Seconds (3 * $attempt)
    }
  }
}

function Ensure-VCRuntime {
  $runtime = Join-Path $env:WINDIR 'System32\vcruntime140.dll'
  if (Test-Path -LiteralPath $runtime -PathType Leaf) {
    Write-Host '[OK] Microsoft Visual C++ runtime is available.'
    return
  }
  Write-Warning 'The Microsoft Visual C++ runtime was not found. Setup will try to add it.'
  $installer = Join-Path $env:TEMP 'b93-vc-redist-x64.exe'
  try {
    Invoke-DownloadWithRetry 'https://aka.ms/vs/17/release/vc_redist.x64.exe' $installer
    $process = Start-Process -FilePath $installer -ArgumentList @('/install','/quiet','/norestart') -Wait -PassThru
    if ($process.ExitCode -notin @(0,1638,3010)) {
      Write-Warning "Visual C++ runtime installer returned code $($process.ExitCode). Binary Python wheels may still include everything required."
    }
  } catch {
    Write-Warning "Visual C++ runtime could not be installed automatically: $($_.Exception.Message)"
  }
}

function Write-CompatibleBackendRequirements {
  param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Destination
  )
  # The upstream file has appeared both as one-package-per-line and as a
  # whitespace-separated list. Filter the known platform-specific entries from
  # the raw text rather than assuming one particular layout.
  $text = Get-Content -LiteralPath $Source -Raw
  $patterns = @(
    '(?im)(?<![A-Za-z0-9_.-])torchvision(?![A-Za-z0-9_.-])(?:\s*[<>=!~][^\s#]*)?',
    '(?im)(?<![A-Za-z0-9_.-])torch(?![A-Za-z0-9_.-])(?:\s*[<>=!~][^\s#]*)?',
    '(?im)(?<![A-Za-z0-9_.-])opencv-python(?![A-Za-z0-9_.-])(?:\s*[<>=!~][^\s#]*)?',
    '(?im)(?<![A-Za-z0-9_.-])httpx(?![A-Za-z0-9_.-])(?:\s*[<>=!~][^\s#]*)?',
    '(?im)pydensecrf\s*@\s*https://github\.com/lucasb-eyer/pydensecrf/archive/refs/heads/master\.zip',
    '(?im)(?<![A-Za-z0-9_.-])bitsandbytes(?![A-Za-z0-9_.-])(?:\s*[<>=!~][^\s#]*)?'
  )
  foreach ($pattern in $patterns) { $text = [regex]::Replace($text, $pattern, ' ') }
  $text = [regex]::Replace($text, '[ \t]+', ' ')
  $text = [regex]::Replace($text, '(?m)^ +| +$', '')
  Set-Content -LiteralPath $Destination -Value $text.Trim() -Encoding UTF8
  Write-Host "Created Windows-compatible backend requirement set: $Destination"
}


function Test-OllamaReady {
  try {
    $response = Invoke-WebRequest 'http://127.0.0.1:11434/api/tags' -UseBasicParsing -TimeoutSec 2
    return $response.StatusCode -ge 200 -and $response.StatusCode -lt 500
  } catch { return $false }
}

function Refresh-ProcessPath {
  $machine = [Environment]::GetEnvironmentVariable('Path','Machine')
  $user = [Environment]::GetEnvironmentVariable('Path','User')
  $parts = @($machine, $user) | Where-Object { $_ }
  if ($parts.Count -gt 0) { $env:Path = ($parts -join ';') }
}

function Test-Python311Candidate {
  param(
    [Parameter(Mandatory=$true)][string]$Exe,
    [string[]]$PrefixArgs = @()
  )
  try {
    if (($Exe -match '[\\/]') -and -not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return $null }
    $result = & $Exe @PrefixArgs -c "import os,sys; print(os.path.abspath(sys.executable) if sys.version_info[:2] == (3,11) else '')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $result) {
      $candidate = (($result | Select-Object -Last 1).ToString()).Trim()
      if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { return $candidate }
    }
  } catch {}
  return $null
}

function Find-Python311 {
  Refresh-ProcessPath

  # Check deterministic and common per-user installation paths first. Winget
  # normally installs Python here, but the current PowerShell process does not
  # always receive the updated PATH immediately after installation.
  $knownPaths = @(
    (Join-Path $DataRoot 'runtime\Python311\python.exe'),
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'),
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311-32\python.exe'),
    (Join-Path $env:ProgramFiles 'Python311\python.exe')
  )
  if (${env:ProgramFiles(x86)}) {
    $knownPaths += (Join-Path ${env:ProgramFiles(x86)} 'Python311\python.exe')
  }

  $registryKeys = @(
    'HKCU:\Software\Python\PythonCore\3.11\InstallPath',
    'HKLM:\Software\Python\PythonCore\3.11\InstallPath',
    'HKLM:\Software\WOW6432Node\Python\PythonCore\3.11\InstallPath'
  )
  foreach ($key in $registryKeys) {
    try {
      $installPath = (Get-Item -LiteralPath $key -ErrorAction Stop).GetValue('')
      if ($installPath) { $knownPaths += (Join-Path $installPath 'python.exe') }
    } catch {}
  }

  foreach ($path in ($knownPaths | Where-Object { $_ } | Select-Object -Unique)) {
    $found = Test-Python311Candidate -Exe $path
    if ($found) { return $found }
  }

  $launcherCandidates = @(
    @{ Exe = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Launcher\py.exe'); Args = @('-3.11') },
    @{ Exe = 'py.exe'; Args = @('-3.11') },
    @{ Exe = 'python.exe'; Args = @() },
    @{ Exe = 'python3.exe'; Args = @() }
  )
  foreach ($launcher in $launcherCandidates) {
    $launcherExe = $launcher['Exe']
    $launcherArgs = $launcher['Args']
    $found = Test-Python311Candidate -Exe $launcherExe -PrefixArgs $launcherArgs
    if ($found) { return $found }
  }
  return $null
}

function Install-PrivatePython311 {
  $runtimeRoot = Join-Path $DataRoot 'runtime\Python311'
  $runtimePython = Join-Path $runtimeRoot 'python.exe'
  $existing = Test-Python311Candidate -Exe $runtimePython
  if ($existing) { return $existing }

  New-Item -ItemType Directory -Force -Path (Split-Path $runtimeRoot) | Out-Null
  $installer = Join-Path $env:TEMP 'b93-python-3.11.9-amd64.exe'
  Write-Host 'Downloading the private Python 3.11 runtime...'
  Write-Host '> Invoke-WebRequest https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'
  Invoke-DownloadWithRetry 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' $installer
  Write-Host ('[OK] Python installer downloaded: ' + $installer)
  $arguments = @(
    '/quiet',
    'InstallAllUsers=0',
    "TargetDir=`"$runtimeRoot`"",
    'PrependPath=0',
    'Include_launcher=0',
    'Include_pip=1',
    'Include_test=0',
    'Include_doc=0',
    'Include_tcltk=0',
    'Shortcuts=0'
  )
  $process = Start-Process -FilePath $installer -ArgumentList $arguments -Wait -PassThru
  if ($process.ExitCode -ne 0) { throw "Private Python installer failed with exit code $($process.ExitCode)" }
  $found = Test-Python311Candidate -Exe $runtimePython
  if (-not $found) { throw "Python installation completed, but python.exe was not found at $runtimePython" }
  return $found
}

function Test-DesktopRuntime {
  param([Parameter(Mandatory=$true)][string]$PythonExe)
  if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { return $false }
  try {
    $savedPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $PythonExe -c "import PySide6, PIL, httpx; from b93torii import __version__; print(__version__)" 2>&1 | ForEach-Object { Write-Host ([string]$_) }
    return $LASTEXITCODE -eq 0
  } catch { return $false } finally { $ErrorActionPreference = $savedPreference }
}

function Test-BackendRuntime {
  param(
    [Parameter(Mandatory=$true)][string]$PythonExe,
    [Parameter(Mandatory=$true)][string]$BackendPath
  )
  if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { return $false }
  if (-not (Test-Path -LiteralPath (Join-Path $BackendPath 'manga_translator') -PathType Container)) { return $false }
  try {
    $savedPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $code = "import sys; sys.path.insert(0, r'" + ($BackendPath -replace "'", "\'") + "'); import torch, cv2, numpy, PIL; import manga_translator; from manga_translator.mask_refinement import text_mask_utils; from manga_translator.detection import get_detector; from manga_translator.config import Detector; get_detector(Detector.default); print('backend runtime ready')"
    & $PythonExe -c $code 2>&1 | ForEach-Object { Write-Host ([string]$_) }
    return $LASTEXITCODE -eq 0
  } catch { return $false } finally { $ErrorActionPreference = $savedPreference }
}

try {
  Write-Stage 16 'Preparing Torii Kado installation'
  if (-not [Environment]::Is64BitOperatingSystem) {
    throw 'Torii Kado requires 64-bit Windows 10 or Windows 11. This PC is running a 32-bit operating system.'
  }
  if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
    Write-Warning 'Windows on ARM was detected. Setup will use Windows x64 emulation; native ARM64 acceleration is not currently included.'
  }
  try {
    $driveName = ([IO.Path]::GetPathRoot($InstallRoot)).TrimEnd('\').TrimEnd(':')
    $freeBytes = (Get-PSDrive -Name $driveName -ErrorAction Stop).Free
    Write-Host ("Free space on install drive: {0:N1} GB" -f ($freeBytes / 1GB))
    if ($freeBytes -lt 12GB) { Write-Warning 'Less than 12 GB is free. AI models and runtime packages may require additional space.' }
  } catch { Write-Warning 'Available disk space could not be checked.' }
  Write-Host '============================================================'
  Write-Host ' Torii Kado v2.2.3.0'
  Write-Host ' Native Windows manga translation workstation'
  Write-Host '============================================================'
  Write-Host "Install folder: $InstallRoot"
  foreach ($obsolete in @('INSTALL.bat','repair.bat','uninstall.bat')) {
    Remove-Item -LiteralPath (Join-Path $InstallRoot $obsolete) -Force -ErrorAction SilentlyContinue
  }

  Write-Stage 20 'Checking the private Python runtime'
  $python = Find-Python311
  if (-not $python) {
    Write-Host 'Python 3.11 was not found. Installing a private runtime in the B93 data folder...'
    Write-Stage 22 'Downloading and installing the private Python runtime'
    $python = Install-PrivatePython311
  }
  Write-Host "Using Python: $python"

  Write-Stage 27 'Preparing the private application environment'
  $venv = Join-Path $InstallRoot '.venv'
  $venvPython = Join-Path $venv 'Scripts\python.exe'
  if ($Repair -and (Test-Path $venv) -and -not (Test-Path $venvPython)) {
    Remove-Item -Recurse -Force $venv
  }
  if (-not (Test-Path $venvPython)) {
    Write-Host 'Creating the private application environment...'
    Invoke-Checked $python -m venv $venv
  }
  Write-Stage 30 'Checking native Windows runtime support'
  Ensure-VCRuntime
  $desktopRuntimeHealthy = Test-DesktopRuntime -PythonExe $venvPython
  if ($desktopRuntimeHealthy) {
    Write-Stage 36 'Reusing the healthy private desktop runtime'
    Write-Host '[OK] Existing Torii Kado desktop packages are healthy. Skipping unnecessary package reinstalls for this application update.'
  } else {
    Write-Stage 32 'Updating Python package tools'
    Invoke-PipInstall -Arguments @('--upgrade','pip','setuptools','wheel')
    Write-Stage 36 'Installing Torii Kado desktop packages'
    Write-Host 'Installing the native desktop application packages...'
    Invoke-PipInstall -Arguments @('-r',(Join-Path $InstallRoot 'requirements.txt'))
  }

  # Use a dedicated, pinned backend so older experimental patches cannot
  # contaminate this release. Large model files may be reused through a local
  # directory junction, but backend source code is never shared.
  Write-Stage 43 'Preparing the isolated OCR and image-repair backend'
  $backendCommit = 'd5a3eee4a7b7b7754b71baa2ee82309dfff468bc'
  $backendRoot = Join-Path $DataRoot 'backend-v1.0.10.10-stable'
  $backend = Join-Path $backendRoot 'manga-image-translator'
  $backendMarker = Join-Path $backend '.b93-backend-commit'
  $oldModelCandidates = @(
    (Join-Path $DataRoot 'backend-v1.0.10.7\manga-image-translator\models'),
    (Join-Path $DataRoot 'backend-v1.0.10.6\manga-image-translator\models'),
    (Join-Path $DataRoot 'backend\manga-image-translator\models'),
    (Join-Path $env:LOCALAPPDATA 'B93\MangaTranslatorBrowser\backend\models'),
    (Join-Path $env:LOCALAPPDATA 'B93\MangaTranslatorBrowser\manga-image-translator\models')
  )
  $needsBackend = -not (Test-Path (Join-Path $backend 'manga_translator') -PathType Container)
  if (-not $needsBackend) {
    try {
      $recordedCommit = (Get-Content -LiteralPath $backendMarker -Raw -ErrorAction Stop).Trim()
      if ($recordedCommit -ne $backendCommit) { $needsBackend = $true }
    } catch { $needsBackend = $true }
  }
  if ($needsBackend) {
    Write-Host "Downloading the pinned manga-image-translator backend at revision $backendCommit..."
    $backendZip = Join-Path $env:TEMP "b93-manga-image-translator-$backendCommit.zip"
    $extractRoot = Join-Path $env:TEMP ("b93-backend-extract-" + [guid]::NewGuid().ToString('N'))
    $stagingBackend = Join-Path $env:TEMP ("b93-backend-stage-" + [guid]::NewGuid().ToString('N'))
    try {
      Invoke-DownloadWithRetry "https://codeload.github.com/zyddnys/manga-image-translator/zip/$backendCommit" $backendZip
      New-Item -ItemType Directory -Force -Path $extractRoot | Out-Null
      Expand-Archive -LiteralPath $backendZip -DestinationPath $extractRoot -Force
      $sourceFolder = Get-ChildItem -LiteralPath $extractRoot -Directory | Select-Object -First 1
      if (-not $sourceFolder -or -not (Test-Path (Join-Path $sourceFolder.FullName 'manga_translator') -PathType Container)) {
        throw 'The downloaded backend archive did not contain the expected manga_translator folder.'
      }
      if (Test-Path $stagingBackend) { Remove-Item -LiteralPath $stagingBackend -Recurse -Force }
      Move-Item -LiteralPath $sourceFolder.FullName -Destination $stagingBackend
      Set-Content -LiteralPath (Join-Path $stagingBackend '.b93-backend-commit') -Value $backendCommit -Encoding ASCII
      if (Test-Path $backendRoot) { Remove-Item -LiteralPath $backendRoot -Recurse -Force }
      New-Item -ItemType Directory -Force -Path $backendRoot | Out-Null
      Move-Item -LiteralPath $stagingBackend -Destination $backend
      Write-Host "[OK] Pinned backend prepared without requiring Git: $backend"
    } finally {
      Remove-Item -LiteralPath $backendZip -Force -ErrorAction SilentlyContinue
      Remove-Item -LiteralPath $extractRoot -Recurse -Force -ErrorAction SilentlyContinue
      Remove-Item -LiteralPath $stagingBackend -Recurse -Force -ErrorAction SilentlyContinue
    }
  } else {
    Write-Host "Reusing isolated pinned OCR backend: $backend"
  }

  $newModels = Join-Path $backend 'models'
  if (-not (Test-Path $newModels)) {
    $oldModels = $oldModelCandidates | Where-Object { Test-Path $_ -PathType Container } | Select-Object -First 1
    if ($oldModels) {
      try {
        New-Item -ItemType Junction -Path $newModels -Target $oldModels | Out-Null
        Write-Host "Reusing downloaded OCR/inpainting model cache: $oldModels"
      } catch {
        Write-Warning "Could not link the previous model cache. Models will download into the isolated backend when first used."
      }
    }
  }
  [Environment]::SetEnvironmentVariable('B93_MANGA_TRANSLATOR_DIR',$backend,'User')
  $env:B93_MANGA_TRANSLATOR_DIR = $backend

  $backendPatch = Join-Path $InstallRoot 'tools\Torii-Kado-v2.2.3.0-Backend-Compatibility.exe'
  if (-not (Test-Path -LiteralPath $backendPatch -PathType Leaf)) {
    throw "The v2.2 backend compatibility helper is missing: $backendPatch"
  }
  Write-Stage 51 'Applying Torii Kado backend compatibility changes'
  Write-Host 'Applying the regression-tested translation and box-layout backend changes...'
  Invoke-Checked $backendPatch $DataRoot $backend
  Invoke-Checked $venvPython -c "from b93torii.backend_guard import ensure_backend_compatibility; import os; print(ensure_backend_compatibility(os.environ['B93_MANGA_TRANSLATOR_DIR']))"

  $backendRuntimeHealthy = $desktopRuntimeHealthy -and (Test-BackendRuntime -PythonExe $venvPython -BackendPath $backend)
  if ($backendRuntimeHealthy) {
    Write-Stage 64 'Reusing healthy OCR and image-processing dependencies'
    Write-Host '[OK] Existing PyTorch, OCR, OpenCV and inpainting dependencies passed the import check. No large packages need to be reinstalled.'
  } else {
    Write-Stage 56 'Selecting a compatible image-processing runtime'
    $hasNvidia = $false
    try {
      $videoControllers = @(Get-CimInstance Win32_VideoController -ErrorAction Stop)
      $hasNvidia = @($videoControllers | Where-Object { $_.Name -match 'NVIDIA' }).Count -gt 0
      Write-Host ('Detected display hardware: ' + (($videoControllers | ForEach-Object { $_.Name }) -join '; '))
    } catch {
      Write-Warning 'Video hardware detection was unavailable. Installing the broadly compatible CPU runtime.'
    }
    if ($hasNvidia) {
      Write-Host 'NVIDIA graphics detected. Installing CUDA-enabled PyTorch; CPU-only mode remains available inside Torii Kado.'
      try {
        Invoke-PipInstall -Arguments @('--upgrade','torch','torchvision','--index-url','https://download.pytorch.org/whl/cu128') -Attempts 2
      } catch {
        Write-Warning 'CUDA PyTorch could not be installed. Falling back to the CPU-compatible PyTorch runtime.'
        Invoke-PipInstall -Arguments @('--upgrade','torch','torchvision','--index-url','https://download.pytorch.org/whl/cpu') -Attempts 2
      }
    } else {
      Write-Host 'No NVIDIA GPU detected. Installing the CPU-compatible PyTorch runtime for AMD, Intel and integrated graphics systems.'
      Invoke-PipInstall -Arguments @('--upgrade','torch','torchvision','--index-url','https://download.pytorch.org/whl/cpu') -Attempts 2
    }

    Write-Stage 64 'Installing OCR and inpainting dependencies'
    Write-Host 'Installing the Windows-compatible OCR and inpainting backend dependencies...'
    $compatibleRequirements = Join-Path $backend 'requirements-b93-windows.txt'
    Write-CompatibleBackendRequirements -Source (Join-Path $backend 'requirements.txt') -Destination $compatibleRequirements
    Invoke-PipInstall -Arguments @('-r',$compatibleRequirements)

    try {
      Invoke-PipInstall -Arguments @('bitsandbytes') -Attempts 1
    } catch {
      Write-Warning 'Optional bitsandbytes acceleration is unavailable on this PC; standard CPU/CUDA paths remain enabled.'
    }
    try {
      Invoke-PipInstall -Arguments @('--extra-index-url','https://pypi.fury.io/abdeladim-s/','rusty-manga-image-translator') -Attempts 1
    } catch {
      Write-Warning 'The Rust detector wheel was unavailable. Torii Kado will use the verified default Python detector.'
    }
  }

  Write-Stage 69 'Verifying the complete OCR and translation backend'
  if (-not (Test-BackendRuntime -PythonExe $venvPython -BackendPath $backend)) {
    throw 'The OCR backend did not pass its full startup test. The previous Torii Kado application will be restored by Setup.'
  }
  Write-Host '[OK] Full manga_translator import and default text detector startup passed.'

  Write-Stage 73 'Checking Ollama and the local translation model'
  if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host 'Installing Ollama for private local text translation...'
    if (Get-Command winget -ErrorAction SilentlyContinue) {
      try { Invoke-Checked winget install --id Ollama.Ollama --exact --accept-package-agreements --accept-source-agreements --silent } catch {
        $script = Invoke-RestMethod 'https://ollama.com/install.ps1'
        Invoke-Expression $script
      }
    } else {
      $script = Invoke-RestMethod 'https://ollama.com/install.ps1'
      Invoke-Expression $script
    }
    $env:PATH += ";$env:LOCALAPPDATA\Programs\Ollama"
  }
  if (-not (Test-OllamaReady)) {
    try {
      $ollamaExe = (Get-Command ollama -ErrorAction Stop).Source
      $OllamaInstallProcess = Start-Process $ollamaExe -ArgumentList 'serve' -WindowStyle Hidden -PassThru -ErrorAction Stop
      Write-Host "Started a temporary Ollama service for model setup (PID $($OllamaInstallProcess.Id))."
    } catch {
      Write-Warning "Ollama could not be started for model setup: $($_.Exception.Message)"
    }
  } else {
    Write-Host 'An existing Ollama service is already running; it will be left untouched.'
  }
  Start-Sleep -Seconds 2
  $preferredModel = 'huihui_ai/qwen3-abliterated:8b-v2-q4_K_M'
  try {
    $models = (& ollama list 2>$null | Out-String)
    if ($models -notmatch [regex]::Escape($preferredModel)) {
      Write-Stage 79 "Downloading local translation model: $preferredModel"
      Write-Host "Downloading local translation model: $preferredModel"
      & ollama pull $preferredModel
      if ($LASTEXITCODE -ne 0) {
        $preferredModel = 'qwen3:8b'
        Write-Warning "Preferred model was unavailable. Downloading fallback: $preferredModel"
        Invoke-Checked ollama pull $preferredModel
      }
    }
  } catch {
    Write-Warning 'Ollama is installed, but the model download could not be completed. Open Settings after installation to choose or download a model.'
  }

  Write-Stage 86 'Saving settings and creating Windows shortcuts'
  New-Item -ItemType Directory -Force -Path $DataRoot | Out-Null
  $settingsPath = Join-Path $DataRoot 'settings-v1.json'
  $defaults = Get-Content (Join-Path $InstallRoot 'default_settings.json') -Raw | ConvertFrom-Json
  if (Test-Path $settingsPath) {
    try { $savedSettings = Get-Content $settingsPath -Raw | ConvertFrom-Json } catch { $savedSettings = $defaults }
  } else { $savedSettings = $defaults }
  # Rebuild the saved object from this release's defaults so obsolete or
  # experimental integration keys from an earlier build cannot survive an
  # upgrade or alter the independent Torii translation path.
  $compatibleSettings = [ordered]@{}
  foreach ($property in $defaults.PSObject.Properties) {
    if ($savedSettings.PSObject.Properties[$property.Name]) {
      $compatibleSettings[$property.Name] = $savedSettings.($property.Name)
    } else {
      $compatibleSettings[$property.Name] = $property.Value
    }
  }
  $savedSettings = [pscustomobject]$compatibleSettings
  $savedSettings | Add-Member -NotePropertyName backend_path -NotePropertyValue $backend -Force
  if ([string]$savedSettings.detector -eq 'paddle') {
    Write-Warning 'The saved Paddle detector requires the optional Rust wheel. Switching this installation to the compatible default detector.'
    $savedSettings | Add-Member -NotePropertyName detector -NotePropertyValue 'default' -Force
  }
  if (-not $savedSettings.localisation_model) { $savedSettings | Add-Member -NotePropertyName localisation_model -NotePropertyValue $preferredModel -Force }
  if (-not $savedSettings.ollama_model) { $savedSettings | Add-Member -NotePropertyName ollama_model -NotePropertyValue $preferredModel -Force }
  foreach ($name in @('box_aware_repair','box_repair_retranslate','box_repair_min_font','localisation_model','story_memory_pages','human_localisation','original_compare_shortcut','original_compare_opacity','stop_ollama_on_exit','hardware_mode','low_vram_cpu_retry','low_vram_max_resolution')) {
    if (-not $savedSettings.PSObject.Properties[$name]) {
      $savedSettings | Add-Member -NotePropertyName $name -NotePropertyValue $defaults.$name -Force
    }
  }
  $savedSettings | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 $settingsPath

  # v1.0.10 project manifests are strict dataclasses. If this package is
  # installed after a later experimental build, remove only fields introduced
  # after v1.0.10 while retaining pages, edits and translation progress.
  $projectsRoot = Join-Path $DataRoot 'projects-v1'
  Get-ChildItem -LiteralPath $projectsRoot -Directory -ErrorAction SilentlyContinue | ForEach-Object {
    $manifest = Join-Path $_.FullName 'project.json'
    if (Test-Path -LiteralPath $manifest) {
      try {
        $project = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
        $scope = [string]$project.text_scope
        if ($scope -eq 'boxed') {
          $project | Add-Member -NotePropertyName bubbles_only -NotePropertyValue $true -Force
        } elseif ($scope) {
          $project | Add-Member -NotePropertyName bubbles_only -NotePropertyValue $false -Force
        }
        if ($project.PSObject.Properties['text_scope']) {
          $project.PSObject.Properties.Remove('text_scope')
        }
        $backup = "$manifest.before-v1.0.10-compatibility.bak"
        if (-not (Test-Path -LiteralPath $backup)) { Copy-Item -LiteralPath $manifest -Destination $backup }
        $project | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $manifest -Encoding UTF8
      } catch {
        Write-Warning "Could not prepare project manifest $manifest for v1.0.10: $($_.Exception.Message)"
      }
    }
  }

  $desktop = [Environment]::GetFolderPath('Desktop')
  $startMenuRoot = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
  $startMenu = Join-Path $startMenuRoot 'Torii Kado'
  New-Item -ItemType Directory -Force -Path $startMenu | Out-Null
  $shell = New-Object -ComObject WScript.Shell
  function New-Shortcut([string]$Path,[string]$Target,[string]$Arguments='') {
    $shortcut = $shell.CreateShortcut($Path)
    $shortcut.TargetPath = $Target
    $shortcut.Arguments = $Arguments
    $shortcut.WorkingDirectory = $InstallRoot
    $icon = Join-Path $InstallRoot 'assets\app-icon.ico'
    if (Test-Path $icon) { $shortcut.IconLocation = $icon }
    $shortcut.Save()
  }
  Get-ChildItem -LiteralPath $desktop -Filter 'Torii Kado*.lnk' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
  Get-ChildItem -LiteralPath $startMenuRoot -Filter 'Torii Kado*.lnk' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
  New-Shortcut (Join-Path $desktop 'Torii Kado.lnk') (Join-Path $InstallRoot 'Torii-Kado.exe')
  New-Shortcut (Join-Path $startMenu 'Torii Kado.lnk') (Join-Path $InstallRoot 'Torii-Kado.exe')
  New-Shortcut (Join-Path $startMenu 'Uninstall Torii Kado.lnk') (Join-Path $InstallRoot 'Uninstall Torii Kado.exe')

  # Earlier releases used a separate versioned application directory. The new
  # stable Programs path replaces those copies while projects/settings/backend
  # data remain under $DataRoot.
  $legacyAppsRoot = Join-Path $DataRoot 'apps'
  Get-ChildItem -LiteralPath $legacyAppsRoot -Directory -Filter 'B93-ToriiLocal-v*' -ErrorAction SilentlyContinue | ForEach-Object {
    try {
      Write-Host "Removing obsolete application copy: $($_.FullName)"
      Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction Stop
    } catch {
      Write-Warning "Could not remove obsolete application copy $($_.FullName): $($_.Exception.Message)"
    }
  }

  Write-Stage 95 'Running final application checks'
  Write-Host 'Running final application checks...'
  Push-Location $InstallRoot
  Invoke-Checked $venvPython -m compileall -q b93torii main.py
  Invoke-Checked $venvPython -c "from b93torii.settings import find_backend, load_settings; import PySide6; print('Backend:', find_backend(load_settings())); print('PySide6:', PySide6.__version__)"
  Invoke-Checked $venvPython -c "import os,sys; sys.path.insert(0, os.environ['B93_MANGA_TRANSLATOR_DIR']); import manga_translator; from manga_translator.detection import get_detector; from manga_translator.config import Detector; get_detector(Detector.default); print('OCR backend import: OK'); print('Default detector: OK')"
  try { Invoke-Checked $venvPython -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')" } catch { Write-Warning $_ }
  Pop-Location
  Write-Stage 100 'Installation completed successfully'
  Write-Host 'Installation completed successfully.'
} catch {
  Write-Stage 100 'Installation failed — see dependency log'
  Write-Host ('INSTALLATION ERROR: ' + $_.Exception.Message)
  Write-Host ('Main installation log: ' + $LogPath)
  Write-Host ('Detailed Python dependency log: ' + $PipLogPath)
  throw
} finally {
  if ($OllamaInstallProcess -and -not $OllamaInstallProcess.HasExited) {
    try {
      Write-Host 'Stopping the temporary Ollama service started by setup...'
      Stop-Process -Id $OllamaInstallProcess.Id -Force -ErrorAction SilentlyContinue
    } catch {}
  }
  Stop-Transcript | Out-Null
}
