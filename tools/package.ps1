# Build the release archives: dist\KKMotionBricks-v<version>-KK.zip and -KKS.zip.
#
# Each archive is laid out to be extracted into the game folder:
#
#   BepInEx\plugins\KKMotionBricks\<game>_KKMotionBricks.dll
#   BepInEx\plugins\KKMotionBricks\server\...        (the files git tracks under server\)
#   BepInEx\plugins\KKMotionBricks\data\somaskel30.json
#   BepInEx\plugins\KKMotionBricks\README.md, LICENSE, THIRD-PARTY-NOTICES.md
#
# With the server folder beside the DLL, the panel finds start.cmd without any setting.
# Only files git tracks are packed, so caches and logs written while the server ran stay out.
#
#   powershell -ExecutionPolicy Bypass -File tools\package.ps1            build, then pack
#   powershell -ExecutionPolicy Bypass -File tools\package.ps1 -NoBuild   pack plugin\bin as it is
param(
    [switch]$NoBuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Dist = Join-Path $Root "dist"
$Stage = Join-Path $Dist "stage"

$source = Get-Content -Raw -Encoding UTF8 (Join-Path $Root "plugin\src\KKMotionBricks.Core\KKMotionBricksPlugin.cs")
if ($source -notmatch 'const string Version = "([0-9.]+)"') { throw "the plugin version was not found" }
$Version = $Matches[1]

if (-not $NoBuild) {
    & dotnet build (Join-Path $Root "plugin\KKMotionBricks.sln") -c Release --nologo -v q
    if ($LASTEXITCODE -ne 0) { throw "the build failed" }
}

# Tracked files only. core.quotepath=off keeps non-ASCII names readable.
$tracked = & git -C $Root -c core.quotepath=off ls-files -- server data
if ($LASTEXITCODE -ne 0 -or -not $tracked) { throw "git ls-files failed" }
$changed = & git -C $Root status --porcelain -- server data
if ($changed) { Write-Warning "server\ or data\ has changes that are not committed; the archive takes the files as they are on disk" }

$extra = @("README.md", "LICENSE", "THIRD-PARTY-NOTICES.md") | Where-Object { Test-Path (Join-Path $Root $_) }
if ($extra -notcontains "LICENSE") { Write-Warning "there is no LICENSE file yet" }

if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
Add-Type -AssemblyName System.IO.Compression.FileSystem

foreach ($game in @("KK", "KKS")) {
    $dll = Join-Path $Root ("plugin\bin\" + $game + "_KKMotionBricks.dll")
    if (-not (Test-Path $dll)) { throw "$dll is missing (build first)" }
    $top = Join-Path $Stage $game
    $home_ = Join-Path $top "BepInEx\plugins\KKMotionBricks"
    New-Item -ItemType Directory -Force $home_ | Out-Null
    Copy-Item $dll $home_
    foreach ($rel in $tracked) {
        $from = Join-Path $Root $rel
        if (-not (Test-Path -LiteralPath $from)) { continue }   # deleted but not committed yet
        $to = Join-Path $home_ $rel
        New-Item -ItemType Directory -Force (Split-Path -Parent $to) | Out-Null
        Copy-Item -LiteralPath $from -Destination $to
    }
    foreach ($rel in $extra) { Copy-Item (Join-Path $Root $rel) $home_ }

    $zip = Join-Path $Dist ("KKMotionBricks-v" + $Version + "-" + $game + ".zip")
    if (Test-Path $zip) { Remove-Item -Force $zip }
    [System.IO.Compression.ZipFile]::CreateFromDirectory($top, $zip)
    $count = (Get-ChildItem -Recurse -File $top).Count
    Write-Host ("{0}  {1} files, {2:N1} MB" -f $zip, $count, ((Get-Item $zip).Length / 1MB))
}
Remove-Item -Recurse -Force $Stage
