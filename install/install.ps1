# Installs Fjotur (its command: `fjotur`) on Windows, then looks at what this machine still needs.
#   powershell -ExecutionPolicy ByPass -c "irm <where this file is published>/install.ps1 | iex"
# FJOTUR_SOURCE: what to install (a wheel's address or path, or a package name); set by the published copy of this file.
# Unpublished and not set, it installs nothing: the name on PyPI is only held, and a copy from the repository is not a release.
# FJOTUR_RELEASE: the release whose signed manifest is checked before anything of it is installed (the published copy
# says which; empty: nothing to check, as for a wheel built here). The checker: the code that checks it.
# Run through `iex`, `exit` would close the owner's own window: a refusal throws instead.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Windows PowerShell 5.1 downloads many times slower while it draws progress

$source = if ($env:FJOTUR_SOURCE) { $env:FJOTUR_SOURCE } else { "" }
$release = if ($null -ne $env:FJOTUR_RELEASE) { $env:FJOTUR_RELEASE } else { "" }
$checker = ''
$repository = "https://github.com/fjotur/fjotur"
if (-not $source) {
    throw "not installed: this copy of install.ps1 does not say what to install. Use the one on a release, irm $repository/releases/latest/download/install.ps1 | iex, or set FJOTUR_SOURCE to a wheel's address or path."
}

# Smart App Control (Windows 11) blocks programs Fjotur uses. Its setting is only read, before anything is downloaded or
# written: on, a new install stops here, and one over an earlier Fjotur goes on once its owner has had time to stop it.
function Get-SmartAppControl($key = "HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy") {
    try { $state = (Get-ItemProperty -LiteralPath $key -Name VerifiedAndReputablePolicyState -ErrorAction Stop).VerifiedAndReputablePolicyState } catch { return "unknown" }
    if ($state -is [int] -and $state -ge 0 -and $state -le 2) { return @("off", "on", "evaluation")[$state] }
    return "unknown"
}
$more = "$repository/blob/main/docs/when-it-fails.md#installing"
if ([Environment]::OSVersion.Version.Build -ge 22000) {   # Windows 11: an earlier Windows has no such setting
    switch (Get-SmartAppControl) {
        "on" {
            if (-not (Test-Path (Join-Path $env:LOCALAPPDATA "fjotur\envs"))) {
                throw @"
not installed: Smart App Control is on in this Windows, and Fjotur does not work with it yet.
Please use another computer, and don't turn this protection off for Fjotur.
More: $more
"@
            }
            Write-Host @"
note: Smart App Control is on in this Windows, and Fjotur does not work with it yet.
This update may well not succeed, and it can take about 10 minutes to find out.
It goes on in 15 seconds. To stop here, press Ctrl+C.
More: $more
"@
            Start-Sleep -Seconds 15
        }
        "evaluation" {
            Write-Host @"
note: Smart App Control is in evaluation on this Windows, and may block some of the programs Fjotur uses.
If Fjotur's page does not open, or no model starts, see:
$more
"@
        }
        "unknown" {
            Write-Host @"
note: the installer could not see whether Smart App Control is on in this Windows. If it is off, there is nothing to do.
If it is on, Fjotur may not run: $more
"@
        }
    }
}

# uv (it installs Python and Fjotur into your user folder; nothing system-wide), this version only, its download checked
# against the sha256 written here. It checks each Python it downloads against the sha256 it carries.
$uvVersion = "0.13.13"
$pythonVersion = "3.13.18"
$uvTargets = @{
    "AMD64" = @("x86_64-pc-windows-msvc", "b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a")
    "ARM64" = @("aarch64-pc-windows-msvc", "c01879cbb34ff21add63abe9a3ff44ce164eebf630b559b9a0fc3776604a86b9")
}
$arch = $env:PROCESSOR_ARCHITECTURE
if ($env:PROCESSOR_ARCHITEW6432) { $arch = $env:PROCESSOR_ARCHITEW6432 }   # a 32-bit PowerShell on a 64-bit Windows
if (-not $uvTargets.ContainsKey($arch)) { throw "Fjotur is not made for this system (Windows $arch)" }
$uvTarget, $uvSha256 = $uvTargets[$arch]

# What a program writes to its error output becomes an error once redirected (Windows PowerShell 5.1), and under "Stop"
# that one line ends the script, so programs run under "Continue" and their exit code is looked at instead.
function Invoke-Checked($program) {
    $given = $args   # inside the block below, $args is the block's own
    & { $ErrorActionPreference = "Continue"; & $program @given }
    if ($LASTEXITCODE -ne 0) { throw "not installed: $(Split-Path -Leaf $program) $($given[0]) did not work (why is said above)" }
}

$work = Join-Path ([IO.Path]::GetTempPath()) ("fjotur-" + [Guid]::NewGuid())
New-Item -ItemType Directory -Path $work | Out-Null
try {
    $uv = Join-Path $env:LOCALAPPDATA "fjotur\uv\$uvVersion\uv.exe"
    if (-not (Test-Path $uv)) {
        Write-Host "downloading uv $uvVersion"
        $zip = Join-Path $work "uv.zip"
        Invoke-WebRequest -UseBasicParsing "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-$uvTarget.zip" -OutFile $zip
        if ((Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower() -ne $uvSha256) {
            throw "not installed: the uv downloaded is not uv $uvVersion as published"
        }
        Expand-Archive -Path $zip -DestinationPath (Join-Path $work "uv")
        New-Item -ItemType Directory -Force -Path (Split-Path $uv) | Out-Null
        Move-Item (Join-Path $work "uv\uv.exe") $uv
    }

    $extras = "whole,front,tray"   # tray: the notification-area icon (it needs nothing installed on Windows)
    $index = @()
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        & { $ErrorActionPreference = "Continue"; & nvidia-smi -L *> $null }
        if ($LASTEXITCODE -eq 0) {
            $extras = "$extras,card"   # an NVIDIA card: the engine on the card, with PyTorch built for it
            # PyTorch built for the CUDA this card's driver runs, from PyTorch's own index (uv reads the driver); everything
            # else from PyPI. A fixed CUDA index falls behind PyPI's newest torch, which on the best match is the CPU build.
            $index = @("--torch-backend", "auto")
        }
    }

    $bin = (& $uv tool dir --bin)
    if ($release) {
        # The release's own files, checked against the manifest its owner signed before any of it is installed: the
        # wheel, and the list of every package it needs by its file's sha256 (one list for each kind of graphics card).
        # The rest, the check for another program called fjotur included, is done by the code carried here
        # (install_release.py), on the Python just installed.
        Invoke-Checked $uv python install --managed-python $pythonVersion
        $python = (& $uv python find --managed-python $pythonVersion)
        $settings = Join-Path $env:APPDATA "fjotur"
        foreach ($file in @("manifest.json", "manifest.json.sig", $source.Substring($source.LastIndexOf("/") + 1),
                            "pylock.none.toml", "pylock.cu126.toml", "pylock.cu132.toml")) {
            Invoke-WebRequest -UseBasicParsing "$repository/releases/download/$release/$file" -OutFile (Join-Path $work $file)
        }
        [IO.File]::WriteAllBytes((Join-Path $work "check.pyz"), [Convert]::FromBase64String($checker))
        Invoke-Checked $python -I (Join-Path $work "check.pyz") install --files $work --seen (Join-Path $settings "release-seen.json") `
            --uv $uv --bin $bin --envs (Join-Path $env:LOCALAPPDATA "fjotur\envs") --settings-folder $settings
    } else {
        # Not a release (a wheel built here, or the package by its name): installed as it is, nothing checked.
        # Another program called fjotur is not replaced: installing over it would take its command away from whoever uses it.
        $other = Get-Command fjotur -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
        if (-not $other -and (Test-Path (Join-Path $bin "fjotur.exe"))) { $other = Join-Path $bin "fjotur.exe" }
        if ($other -and -not ((& { $ErrorActionPreference = "Continue"; & $uv tool list 2>$null }) -match "^fjotur ")) {
            throw "another program called fjotur is already here ($other), not this one; it is left as it is."
        }
        Write-Host "installing Fjotur ($extras)"
        if ($source -match "^(https?://|[A-Za-z]:\\|\.|/)") { $spec = "fjotur[$extras] @ $source" } else { $spec = "$source[$extras]" }
        Invoke-Checked $uv tool install --force --managed-python --python $pythonVersion @index $spec
    }
    & { $ErrorActionPreference = "Continue"; & $uv tool update-shell *> $null }
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}

& (Join-Path $bin "fjotur.exe") setup
