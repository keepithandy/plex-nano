param(
    [string]$Distro = "Ubuntu",
    [string]$Root = "~/plex-7b"
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw "WSL is unavailable."
}
# Invoke a native shell script rather than passing a multiline bash -c argument.
$script = Join-Path $PSScriptRoot "start-plex7b.sh"
if (-not (Test-Path -LiteralPath $script)) { throw "Missing start-plex7b.sh" }
# Use WSL's own path handling; no shell source is passed through PowerShell.
$linuxRoot = $Root
if ($linuxRoot.StartsWith("~/")) {
    $homePath = (& wsl.exe -d $Distro -- printenv HOME | Select-Object -First 1)
    if ($LASTEXITCODE -ne 0 -or -not $homePath) { throw "Cannot resolve WSL home" }
    $linuxRoot = $homePath.TrimEnd('/') + "/" + $linuxRoot.Substring(2)
}
& wsl.exe -d $Distro -- bash "$linuxRoot/scripts/start-plex7b.sh" $linuxRoot
if ($LASTEXITCODE -ne 0) { throw "Plex 7B exited with code $LASTEXITCODE. No legacy fallback attempted." }
