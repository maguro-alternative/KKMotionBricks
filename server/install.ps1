# Installs what the motion server needs outside the repository: the MotionBricks checkout (pinned
# commit), its three model files, its Python environment and ONNX Runtime. Safe to run again: it
# keeps what is already in place and only fetches what is missing or damaged.
#
#   server\install.cmd                      -> C:\motiongen\motionbricks
#   server\install.cmd -Target D:\motiongen -> D:\motiongen\motionbricks (then set MOTIONGEN_MOTIONBRICKS)
#   server\install.cmd -Cuda                -> also TensorRT, for the cuda backend
#   server\install.cmd -Kimodo              -> also Kimodo (motion from an English prompt), C:\motiongen\kimodo
#   server\install.cmd -Kimodo -Llama       -> also the Llama 3 text encoder, so that any English prompt works
#
# TensorRT is left out unless -Cuda is given: the cpu and directml backends do not load it, it is
# about 2.4 GB, and its packages are stubs that download the real wheels while they are built,
# which fails on machines where antivirus HTTPS scanning sets SSLKEYLOGFILE.
#
# Works in Windows PowerShell 5.1. Saved as UTF-8 with a BOM, which 5.1 needs for the Japanese text.
param(
    # Folder that will hold the "motionbricks" folder.
    [string]$Target = "",
    # Also install TensorRT, which only the cuda backend (NVIDIA GPUs) needs.
    [switch]$Cuda,
    # Also install Kimodo: its source, a Python 3.10 environment with PyTorch (CUDA 12.8) and its model,
    # about 6 GB. Without -Llama only the bundled sample prompts work.
    [switch]$Kimodo,
    # Also install the Llama 3 text encoder for Kimodo (8 GB), so that any English prompt works. Giving this
    # switch means agreeing to the Meta Llama 3 Community License and its Acceptable Use Policy.
    [switch]$Llama
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
# uv and curl write UTF-8; without this their output is decoded with the console's code page
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# MotionBricks commit that MMD-AINakawari verified; the bridge files are written against it.
$Commit = "54fc563aeaaf819a753d72cc9fdc6713989cdd43"
$PythonVersion = "3.12.12"
# Git LFS files: the GitHub zip only carries their pointers.
$Assets = @(
    @{ Path = "motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx"; Sha256 = "856419dc72aeb14e591eebf4dd0ea05734a2506ddb00bcd39dd6dac2ad60f4fb" },
    @{ Path = "motionbricks/assets/onnx/soma/mmm_v6_soma_fp16.onnx"; Sha256 = "6c9f78e23decbda8e1cfd1b0cc96980ea4b24b3ca2c808d03b058f48f82fc9ef" },
    @{ Path = "motionbricks/assets/human/soma_base_skel_minimal_no_root.usd"; Sha256 = "4ab93d78a0f1c06d3bcbedee5ceebb5d9d5b002fd0a88638e9399ed80b61871d" }
)

# Windows' own curl and tar, by full path: a GNU tar earlier in PATH (Git for Windows, MSYS2) reads
# "C:\..." as a remote host and cannot unpack zip files.
$Curl = Join-Path $env:SystemRoot "System32\curl.exe"
$Tar = Join-Path $env:SystemRoot "System32\tar.exe"

$TensorRt = "tensorrt-cu12", "tensorrt-cu12-libs", "tensorrt-cu12-bindings"

# Kimodo, pinned to what MMD-AINakawari 0.8.0 verified (its installer/pins.py).
$KimodoCommit = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"
$KimodoPython = "3.10.19"
$KimodoModelRepo = "nvidia/Kimodo-SOMA-RP-v1.2"
$KimodoModelRevision = "0e3c89024d896064b6851201373f7834784a386b"
# Kimodo's post-processing needs a C++ module that its setup.py would build with CMake and a compiler.
# MMD-AINakawari ships one built from the same commit; it is taken from that release.
$PrebuiltZip = "https://github.com/BeamManP/MMD-AINakawari/releases/download/v0.8.0/MMD-AINakawari-0.8.0.zip"
$PrebuiltPyd = "_motion_correction.cp310-win_amd64.pyd"
$PrebuiltSha256 = "83a6c5230b6e324aa9d70d523733c43ac338b371712de2247a3ae64ca95ce092"
# The text encoder: LLM2Vec + Llama 3 8B as one GGUF (Q8_0), from a third party's repository, so pinned by
# commit and checked by hash. Run by llama.cpp's llama-server (official CPU build). Same pins as MMD-AINakawari 0.8.0.
$TextRepo = "fernandotonon/Llama-3-LLM2Vec-8B-Kimodo-TextEncoder-GGUF"
$TextRevision = "d9931ecb2e20c7f0fd6c86284cd00eb83154bdf9"
$TextGguf = "Llama-3-LLM2Vec-8B-Kimodo-TextEncoder-Q8_0.gguf"
$TextSha256 = "332f86e0b7f5eb022795bd00507245d2efe12f5b5057cedcce678d8a32ad4ce6"
$TextSize = 7982601376
$TextLicenses = "LICENSE-Llama-3.txt", "USE_POLICY-Llama-3.md", "NOTICE-Llama-3.txt", "LICENSE-LLM2Vec-MIT.txt", "README.md"
$LlamaCppZip = "https://github.com/ggml-org/llama.cpp/releases/download/b12170/llama-b12170-bin-win-cpu-x64.zip"
$LlamaCppSha256 = "29ca39fe6ac853b735738cf28aabfe9a9af6bf502f34f52d43c1a24d61d69450"

function Step([string]$text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Fail([string]$text) { Write-Host ""; Write-Host "失敗: $text" -ForegroundColor Red; exit 1 }

# Native tools write progress to stderr; with ErrorActionPreference=Stop, 5.1 would turn that into
# an exception. Run them with it relaxed and judge by the exit code.
function Run([string]$exe, [string[]]$arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $exe @arguments 2>&1 | ForEach-Object {
            # stderr lines arrive as error records; an empty one would print its type name
            if ($_ -is [System.Management.Automation.ErrorRecord]) { Write-Host "  $($_.Exception.Message)" } else { Write-Host "  $_" }
        }
    }
    finally { $ErrorActionPreference = $old }
    return $LASTEXITCODE
}

# .NET directly: Get-FileHash is missing when Windows PowerShell is started from PowerShell 7,
# which hands down its own module path.
function Sha256Of([string]$path) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($path)
    try { return ([System.BitConverter]::ToString($sha.ComputeHash($stream)) -replace "-", "").ToLowerInvariant() }
    finally { $stream.Dispose(); $sha.Dispose() }
}

function Download([string]$url, [string]$destination) {
    $code = Run $Curl @("-fsSL", "--retry", "3", "-o", $destination, $url)
    if ($code -ne 0) { Fail "ダウンロードできませんでした($url)。ネットワークを確認して、もう一度実行してください" }
}

if ($Target -eq "") {
    if ($env:MOTIONGEN_MOTIONBRICKS) { $Target = Split-Path -Parent $env:MOTIONGEN_MOTIONBRICKS }
    else { $Target = "C:\motiongen" }
}
$Target = [System.IO.Path]::GetFullPath($Target)
$Home_ = Join-Path $Target "motionbricks"
$Python = Join-Path $Home_ ".venv\Scripts\python.exe"
$Requirements = Join-Path $PSScriptRoot "bridge\ort-motionbricks.txt"

Write-Host "KKMotionBricks 中割りサーバーの導入"
Write-Host "導入先: $Home_"
if ($Cuda) { Write-Host "方式: CPU / DirectML と CUDA(必要な空き容量: 約 5GB)" }
else { Write-Host "方式: CPU / DirectML(必要な空き容量: 約 2.5GB)" }

Step "1/5 必要な道具の確認"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Fail "uv が見つかりません。https://docs.astral.sh/uv/ の手順で入れてから(例: winget install astral-sh.uv)、新しい窓でもう一度実行してください"
}
foreach ($tool in $Curl, $Tar) {
    if (-not (Test-Path $tool)) { Fail "$tool が見つかりません(Windows 10 1803 以降に入っています)" }
}
Write-Host "  uv、curl、tar があります"

Step "2/5 MotionBricks 本体"
if (Test-Path (Join-Path $Home_ "pyproject.toml")) {
    Write-Host "  既にあります。そのまま使います"
} else {
    if (Test-Path $Home_) { Fail "$Home_ はありますが、MotionBricks ではないようです。フォルダを確認するか、-Target で別の場所を指定してください" }
    New-Item -ItemType Directory -Force $Target | Out-Null
    $zip = Join-Path $Target "motionbricks-$Commit.zip"
    $unpacked = Join-Path $Target "motionbricks-$Commit"
    Write-Host "  ダウンロードしています…"
    Download "https://github.com/NVlabs/motionbricks/archive/$Commit.zip" $zip
    if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
    if ((Run $Tar @("-xf", $zip, "-C", $Target)) -ne 0) { Fail "展開できませんでした($zip)" }
    Rename-Item $unpacked "motionbricks"
    Remove-Item $zip
    Write-Host "  展開しました"
}

Step "3/5 モデル(3 ファイル、約 1.1GB)"
foreach ($asset in $Assets) {
    $file = Join-Path $Home_ ($asset.Path -replace "/", "\")
    $name = Split-Path -Leaf $file
    if ((Test-Path $file) -and ((Sha256Of $file) -eq $asset.Sha256)) {
        Write-Host "  ${name}: 既にあります"
        continue
    }
    Write-Host "  ${name}: ダウンロードしています…"
    $partial = "$file.download"
    Download "https://media.githubusercontent.com/media/NVlabs/motionbricks/$Commit/$($asset.Path)" $partial
    $hash = Sha256Of $partial
    if ($hash -ne $asset.Sha256) {
        Remove-Item $partial
        Fail "$name の中身が想定と違います(SHA-256 が一致しません)。もう一度実行してください"
    }
    Move-Item -Force $partial $file
    Write-Host "  ${name}: 確認しました"
}

Step "4/5 Python 環境(数分かかります)"
$env:UV_NO_CONFIG = "1"
# --inexact: a second run must not remove ONNX Runtime, which is not in MotionBricks' lock file
Push-Location $Home_
try {
    $sync = @("sync", "--frozen", "--inexact", "--python", $PythonVersion)
    if (-not $Cuda) { foreach ($package in $TensorRt) { $sync += @("--no-install-package", $package) } }
    if ((Run "uv" $sync) -ne 0) {
        if ($Cuda -and $env:SSLKEYLOGFILE) {
            Write-Host ""
            Write-Host "  環境変数 SSLKEYLOGFILE が設定されています(ウイルス対策ソフトの HTTPS 検査が設定することがあります)。" -ForegroundColor Yellow
            Write-Host "  TensorRT は組み込みの途中で本体をダウンロードしますが、この変数があると Python の通信が失敗します。" -ForegroundColor Yellow
            Write-Host "  CUDA 方式が不要なら、-Cuda を付けずに実行してください。" -ForegroundColor Yellow
        }
        Fail "Python 環境を作れませんでした(uv sync)。上の出力を確認してください"
    }
} finally { Pop-Location }
if (-not (Test-Path $Python)) { Fail "Python 環境ができていません($Python)" }

Step "5/5 ONNX Runtime(CPU / DirectML 方式で使う。約 125MB)"
if ((Run "uv" @("pip", "install", "--python", $Python, "--require-hashes", "-r", $Requirements)) -ne 0) { Fail "ONNX Runtime を入れられませんでした。上の出力を確認してください" }
if ((Run $Python @("-c", "import onnxruntime, motionbricks; print('onnxruntime', onnxruntime.__version__)")) -ne 0) { Fail "入れたものを読み込めませんでした" }

if ($Kimodo) {
    $KHome = Join-Path $Target "kimodo"
    $KRepo = Join-Path $KHome "repo"
    $KPython = Join-Path $KHome ".venv\Scripts\python.exe"
    $KBridge = Join-Path $PSScriptRoot "bridge\kimodo\installer"
    Write-Host ""
    Write-Host "Kimodo の導入(必要な空き容量: 約 8GB)"
    Write-Host "導入先: $KHome"

    Step "K1/5 Kimodo 本体"
    if (Test-Path (Join-Path $KRepo "pyproject.toml")) {
        Write-Host "  既にあります。そのまま使います"
    } else {
        New-Item -ItemType Directory -Force $KHome | Out-Null
        $zip = Join-Path $KHome "kimodo-$KimodoCommit.zip"
        $unpacked = Join-Path $KHome "kimodo-$KimodoCommit"
        Write-Host "  ダウンロードしています…"
        Download "https://github.com/nv-tlabs/kimodo/archive/$KimodoCommit.zip" $zip
        if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
        if ((Run $Tar @("-xf", $zip, "-C", $KHome)) -ne 0) { Fail "展開できませんでした($zip)" }
        Rename-Item $unpacked "repo"
        Remove-Item $zip
        Write-Host "  展開しました"
    }

    Step "K2/5 Python 環境(PyTorch など約 5GB。回線によって 10 分～1 時間かかります)"
    $env:UV_HTTP_TIMEOUT = "300"   # one wheel is 2.5 GB; uv's default gives up after 30 s without data
    if (-not (Test-Path $KPython)) {
        if ((Run "uv" @("venv", (Join-Path $KHome ".venv"), "--python", $KimodoPython)) -ne 0) { Fail "Python 環境を作れませんでした(uv venv)" }
    }
    if ((Run "uv" @("pip", "install", "--python", $KPython, "--require-hashes", "--index-strategy", "unsafe-best-match",
                "-r", (Join-Path $KBridge "kimodo-requirements.txt"))) -ne 0) { Fail "Kimodo の部品を入れられませんでした。上の出力を確認してください" }

    Step "K3/5 Kimodo を環境に入れる"
    $env:SKIP_MOTION_CORRECTION_IN_SETUP = "1"   # do not build the C++ module; the prebuilt one is placed next
    if ((Run "uv" @("pip", "install", "--python", $KPython, "--no-deps", "--no-build-isolation", $KRepo)) -ne 0) { Fail "Kimodo を入れられませんでした。上の出力を確認してください" }

    Step "K4/5 仕上げの補正の部品"
    $site = Join-Path $KHome ".venv\Lib\site-packages\motion_correction"
    $pyd = Join-Path $site $PrebuiltPyd
    if ((Test-Path $pyd) -and ((Sha256Of $pyd) -eq $PrebuiltSha256)) {
        Write-Host "  既にあります"
    } else {
        $zip = Join-Path $KHome "prebuilt.zip"
        $unpacked = Join-Path $KHome "prebuilt"
        Write-Host "  ダウンロードしています(約 70MB)…"
        Download $PrebuiltZip $zip
        if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
        New-Item -ItemType Directory -Force $unpacked | Out-Null
        if ((Run $Tar @("-xf", $zip, "-C", $unpacked, "MMD-AINakawari/prebuilt")) -ne 0) { Fail "展開できませんでした($zip)" }
        Remove-Item $zip
        $from = Join-Path $unpacked "MMD-AINakawari\prebuilt"
        if ((Sha256Of (Join-Path $from $PrebuiltPyd)) -ne $PrebuiltSha256) { Fail "部品の中身が想定と違います(SHA-256 が一致しません)" }
        if (Test-Path $site) { Remove-Item -Recurse -Force $site }
        Copy-Item -Recurse (Join-Path $KRepo "MotionCorrection\python\motion_correction") $site
        Copy-Item (Join-Path $from $PrebuiltPyd) $pyd
        # its licence texts stay next to the environment
        New-Item -ItemType Directory -Force (Join-Path $KHome "licenses") | Out-Null
        Copy-Item (Join-Path $from "LICENSE_*.txt") (Join-Path $KHome "licenses")
        Remove-Item -Recurse -Force $unpacked
    }
    if ((Run $KPython @("-c", "import torch, kimodo, motion_correction._motion_correction; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())")) -ne 0) { Fail "入れたものを読み込めませんでした" }

    Step "K5/5 Kimodo のモデル(約 1.1GB)"
    # Fetched with curl into the layout huggingface_hub reads (snapshots\<revision> and refs\main), not with
    # huggingface_hub itself: Python checks certificates against its own list, which fails where antivirus
    # HTTPS scanning re-signs connections. Windows' curl uses the system's certificates.
    $repoDir = Join-Path $KHome ("hf_cache\models--" + ($KimodoModelRepo -replace "/", "--"))
    $snapshot = Join-Path $repoDir "snapshots\$KimodoModelRevision"
    $ref = Join-Path $repoDir "refs\main"
    if ((Test-Path $ref) -and ((Get-Content $ref -Raw).Trim() -eq $KimodoModelRevision)) {
        Write-Host "  既にあります"
    } else {
        $listing = Join-Path $KHome "model-files.json"
        Download "https://huggingface.co/api/models/$KimodoModelRepo/tree/${KimodoModelRevision}?recursive=true" $listing
        $entries = Get-Content $listing -Raw -Encoding UTF8 | ConvertFrom-Json
        Remove-Item $listing
        foreach ($entry in $entries) {
            if ($entry.type -ne "file") { continue }
            $file = Join-Path $snapshot ($entry.path -replace "/", "\")
            $sha = $null
            if ($entry.lfs) { $sha = $entry.lfs.oid }
            if ((Test-Path $file) -and ((Get-Item $file).Length -eq $entry.size) -and (-not $sha -or (Sha256Of $file) -eq $sha)) { continue }
            Write-Host "  $($entry.path): ダウンロードしています…"
            New-Item -ItemType Directory -Force (Split-Path -Parent $file) | Out-Null
            $partial = "$file.download"
            Download "https://huggingface.co/$KimodoModelRepo/resolve/$KimodoModelRevision/$($entry.path)" $partial
            if (((Get-Item $partial).Length -ne $entry.size) -or ($sha -and (Sha256Of $partial) -ne $sha)) {
                Remove-Item $partial
                Fail "$($entry.path) の中身が想定と違います。もう一度実行してください"
            }
            Move-Item -Force $partial $file
        }
        # Kimodo looks the model up by "main"; written last, so a broken-off download is not taken for a complete one
        New-Item -ItemType Directory -Force (Split-Path -Parent $ref) | Out-Null
        [System.IO.File]::WriteAllText($ref, $KimodoModelRevision, [System.Text.Encoding]::ASCII)
        Write-Host "  確認しました"
    }
}

if ($Llama) {
    $KHome = Join-Path $Target "kimodo"
    if (-not (Test-Path (Join-Path $KHome ".venv\Scripts\python.exe"))) { Fail "Kimodo が入っていません。-Kimodo -Llama のように、-Kimodo も付けて実行してください" }
    Write-Host ""
    Write-Host "英文の読み取り(Llama 3)の導入(必要な空き容量: 約 8GB、動かすときのメモリ: 約 8GB)"
    Write-Host "Built with Meta Llama 3。-Llama を付けた実行は、次の 2 つへの同意を意味します:"
    Write-Host "  https://huggingface.co/$TextRepo/blob/main/LICENSE-Llama-3.txt"
    Write-Host "  https://huggingface.co/$TextRepo/blob/main/USE_POLICY-Llama-3.md"

    Step "L1/2 llama.cpp(約 25MB)"
    $cppDir = Join-Path $KHome "llamacpp"
    if (Test-Path (Join-Path $cppDir "llama-server.exe")) {
        Write-Host "  既にあります"
    } else {
        $zip = Join-Path $KHome "llamacpp.zip"
        $unpacked = Join-Path $KHome "llamacpp.unpack"
        Download $LlamaCppZip $zip
        if ((Sha256Of $zip) -ne $LlamaCppSha256) { Remove-Item $zip; Fail "llama.cpp の中身が想定と違います(SHA-256 が一致しません)。もう一度実行してください" }
        if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
        New-Item -ItemType Directory -Force $unpacked | Out-Null
        if ((Run $Tar @("-xf", $zip, "-C", $unpacked)) -ne 0) { Fail "展開できませんでした($zip)" }
        Remove-Item $zip
        # the zip has had its files at the top or in one folder, depending on the build
        $exe = Get-ChildItem -Recurse -Filter "llama-server.exe" $unpacked | Select-Object -First 1
        if (-not $exe) { Fail "llama-server.exe が zip の中に見つかりません" }
        # renamed into place last, so a broken-off run is not taken for a complete one
        if (Test-Path $cppDir) { Remove-Item -Recurse -Force $cppDir }
        Move-Item $exe.DirectoryName $cppDir
        if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
        Write-Host "  展開しました"
    }

    Step "L2/2 Llama 3 のモデル(約 8GB。回線によって 10 分～1 時間かかります)"
    $textDir = Join-Path $KHome "text_encoder"
    $gguf = Join-Path $textDir $TextGguf
    New-Item -ItemType Directory -Force $textDir | Out-Null
    foreach ($name in $TextLicenses) {
        $file = Join-Path $textDir $name
        if (-not (Test-Path $file)) { Download "https://huggingface.co/$TextRepo/resolve/$TextRevision/$name" $file }
    }
    # The file gets its name only after its hash was checked, so its presence means it is complete.
    if (Test-Path $gguf) {
        Write-Host "  既にあります"
    } else {
        $partial = "$gguf.download"
        Write-Host "  ダウンロードしています(途中で止まっても、もう一度実行すれば続きから始まります)…"
        # -C -: continue a partial file. Not through Run: the progress meter is the only sign of life for an hour.
        & $Curl "-fL" "--retry" "5" "--retry-delay" "5" "-C" "-" "-o" $partial "https://huggingface.co/$TextRepo/resolve/$TextRevision/$TextGguf"
        if ($LASTEXITCODE -ne 0) { Fail "ダウンロードできませんでした。ネットワークを確認して、もう一度実行してください(続きから始まります)" }
        Write-Host "  中身を確かめています(1～2 分)…"
        if (((Get-Item $partial).Length -ne $TextSize) -or ((Sha256Of $partial) -ne $TextSha256)) {
            Remove-Item $partial
            Fail "モデルの中身が想定と違います(SHA-256 が一致しません)。もう一度実行してください"
        }
        Move-Item -Force $partial $gguf
        Write-Host "  確認しました"
    }
}

Write-Host ""
Write-Host "導入が終わりました。" -ForegroundColor Green
if ($Home_ -ne "C:\motiongen\motionbricks" -and $env:MOTIONGEN_MOTIONBRICKS -ne $Home_) {
    Write-Host "既定と違う場所に入れたので、サーバーを起動する前に環境変数を設定してください:"
    Write-Host "  setx MOTIONGEN_MOTIONBRICKS `"$Home_`""
}
Write-Host "サーバーは server\start.cmd で起動します。"
