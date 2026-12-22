# 中割りサーバー

KKMotionBricks のプラグインから呼ばれる、ローカルの補助サーバーです。Timeline の 2 つのキーの間の動きを、NVIDIA の [MotionBricks](https://github.com/NVlabs/motionbricks) で生成します。スタジオの中ではモデルを動かせないので、別のプロセスとして起動しておきます。

Windows 専用です。既定では CPU で動き、GPU は使いません。

## 必要なもの

- Windows 10/11
- [uv](https://docs.astral.sh/uv/)
- ディスク約 2.5GB(モデル 1.1GB、Python 環境 0.8GB、キャッシュ)。CUDA 方式も入れる場合は約 5GB
- メモリ約 1GB(生成中)

モデルと Python 環境はこのリポジトリには含めません。下の手順で別の場所(例: `C:\motiongen`)に入れます。

## セットアップ

先に [uv](https://docs.astral.sh/uv/) を入れてから(例: `winget install astral-sh.uv`)、次を実行します。

```powershell
server\install.cmd
```

MotionBricks 本体、モデル 3 ファイル(約 1.1GB)、Python 環境、ONNX Runtime を `C:\motiongen\motionbricks` に入れます。回線にもよりますが数分かかります。

- 途中で失敗したら、もう一度実行してください。済んでいるところは飛ばし、足りないものだけを入れ直します。
- モデルは SHA-256 を確かめてから置きます。一致しなければ置かずに止まります。
- 別の場所に入れるには `server\install.cmd -Target D:\motiongen` のように指定します。その場合は、最後に表示される `setx MOTIONGEN_MOTIONBRICKS ...` を実行してからサーバーを起動してください。
- 既定では CPU 方式と DirectML 方式に必要なものだけを入れます。CUDA 方式(NVIDIA の GPU)も使うなら `server\install.cmd -Cuda` で TensorRT(約 2.4GB)を足します。あとから足すこともできます。
- `-Cuda` が「OPENSSL_Uplink ... no OPENSSL_Applink」で失敗する場合は、環境変数 `SSLKEYLOGFILE` が原因です。ウイルス対策ソフトの HTTPS 検査が設定することがあり、TensorRT が組み込みの途中で行うダウンロードがこれで失敗します。CPU 方式で足りるなら `-Cuda` を付けずに済ませるのが簡単です。

### 手で入れる場合

スクリプトがやっていることは次のとおりです。MotionBricks は、MMD-AINakawari が動作確認したコミットに固定しています。`<KKMotionBricks>` はこのリポジトリの場所に読み替えてください。

```powershell
$commit = "54fc563aeaaf819a753d72cc9fdc6713989cdd43"
New-Item -ItemType Directory -Force C:\motiongen | Out-Null
cd C:\motiongen
curl.exe -sSL -o mb.zip "https://github.com/NVlabs/motionbricks/archive/$commit.zip"
tar -xf mb.zip; Rename-Item "motionbricks-$commit" motionbricks; Remove-Item mb.zip

# GitHub の zip には LFS の実体が入らないので、使う 3 ファイルだけ取り直す
cd motionbricks
foreach ($f in "motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx",
               "motionbricks/assets/onnx/soma/mmm_v6_soma_fp16.onnx",
               "motionbricks/assets/human/soma_base_skel_minimal_no_root.usd") {
  curl.exe -sSL -o $f "https://media.githubusercontent.com/media/NVlabs/motionbricks/$commit/$f"
}

$env:UV_NO_CONFIG = "1"
# TensorRT は CUDA 方式でしか使わないので入れない(CUDA 方式も使うなら --no-install-package の 3 つを外す)
uv sync --frozen --python 3.12.12 --no-install-package tensorrt-cu12 --no-install-package tensorrt-cu12-libs --no-install-package tensorrt-cu12-bindings

# CPU / DirectML 方式で使う ONNX Runtime(版と sha256 を固定、約 125MB)
uv pip install --python .venv\Scripts\python.exe --require-hashes -r <KKMotionBricks>\server\bridge\ort-motionbricks.txt
```

ダウンロードした 3 ファイルの SHA-256 は次のとおりです(`Get-FileHash` で確認できます)。

| ファイル | SHA-256 |
|---|---|
| `mmm_v6_soma_fp32.onnx` | `856419dc72aeb14e591eebf4dd0ea05734a2506ddb00bcd39dd6dac2ad60f4fb` |
| `mmm_v6_soma_fp16.onnx` | `6c9f78e23decbda8e1cfd1b0cc96980ea4b24b3ca2c808d03b058f48f82fc9ef` |
| `soma_base_skel_minimal_no_root.usd` | `4ab93d78a0f1c06d3bcbedee5ceebb5d9d5b002fd0a88638e9399ed80b61871d` |

## 起動

```powershell
server\start.cmd
```

`http://127.0.0.1:8768` で待ち受けます。このパソコンの中からしかつながりません。

- MotionBricks を別の場所に入れた場合は、環境変数 `MOTIONGEN_MOTIONBRICKS` でフォルダを指定します。
- ポートは `start.cmd --port 8770` のように変えられます。変えたときは、プラグインの設定 `Server` の `Url` も合わせてください。

### 計算の方式

`start.cmd --backend directml` のように選びます(環境変数 `MOTIONGEN_BACKEND` でも可)。どの方式でも出来る動きはほぼ同じです(CPU と CUDA の差は回転で最大 0.04 度、腰の位置で 0.02mm)。

| 方式 | 使うもの | 生成 1 回(30 フレーム) | VRAM | メモリ |
|---|---|---|---|---|
| `cpu`(既定) | CPU のみ(ONNX Runtime) | 0.27 秒 | 0 | 約 950MB |
| `directml` | DirectX 12 対応の GPU(ONNX Runtime) | 0.23 秒 | 約 0.8GB | 未測定 |
| `cuda` | NVIDIA の GPU(MotionBricks 標準の TensorRT) | 0.22 秒 | 約 0.85GB | 約 525MB |

数字は Ryzen 5 3600・RTX 3060・スタジオ起動中の実測です(2026-11-11)。NVIDIA の GPU が無い PC と、Radeon・Intel の GPU では確認できていません。このリポジトリのサーバーでは、`cpu` と `directml` を 2026-12-21 に測り直しました(スタジオは起動せず、30 フレームで CPU 0.26 秒、DirectML 0.22 秒。2 つの結果の差は 0.001° 以内)。

- `cpu`: 初回だけ計算用の部品のコンパイルで約 7 秒かかります。
- `directml`: 初回だけモデルの変換で約 15 秒かかり、変換したモデルでディスクを約 0.7GB 使います。変換中はメモリを多く使います。
- `cuda`: `server\install.cmd -Cuda` で TensorRT を入れた場合だけ使えます。その GPU での初回だけ、TensorRT のエンジン作成で 1〜2 分かかります。

モデルを動かすプロセスは最初の生成のときに起動し、5 分使わなければ自動で終了してメモリを返します。サーバー本体は常駐しても約 30MB です。記録は MotionBricks のフォルダの隣の `kkmotionbricks-worker.log` に残ります。

## Kimodo(パターンから動きを作る、任意)

NVIDIA の [Kimodo](https://github.com/nv-tlabs/kimodo) を入れると、パネルで「パターンから作る」を選べるようになります。英文に沿った動きを、選んだキーのポーズを通るように作ります。入れなくても、キーの間を埋める機能はそのまま使えます。

```powershell
server\install.cmd -Kimodo
```

`C:\motiongen\kimodo` に、Kimodo 本体、Python 3.10 と PyTorch(CUDA 12.8)の環境、モデルを入れます。ディスクを約 6GB 使い、ダウンロードは約 4GB です。回線によって 10 分〜1 時間かかります。入れたあとは、いつもどおり `server\start.cmd` で起動します。

- **この導入だけでは、使える英文はサンプルの 64 文です。** 読み取り済みの結果が同梱されている文しか使えません。それ以外の文を送ると、サーバーは 400(`prompt_not_cached`)を返します。自由な英文を使うには、下の「自由な英文(Llama 3)」を入れます。
- NVIDIA の GPU が必要です(確認したのは RTX 3060)。生成中の VRAM は約 2.6GB(元の README の値)です。GPU が無い場合は `start.cmd --kimodo-backend cpu` で動きますが、遅くなります(Ryzen 5 3600 で、2 秒の動きに約 65 秒、3 秒の動きに約 85 秒。CUDA では約 5 秒)。追加の導入は要りません。`--kimodo-backend directml` も選べますが、動かして確かめていません。追加の部品(`bridge/kimodo/installer/ort-kimodo.txt`)が要り、導入スクリプトはまだ入れません。
- 速さ(Ryzen 5 3600、RTX 3060、スタジオは起動していない状態): 起動して最初の 1 回は読み込みを含めて約 17 秒、2 回目からは 3 秒の動きで約 5.6 秒です。
- 1 回に作れるのは 300 フレーム(10 秒)までです。
- Kimodo のプロセスも、5 分使わなければ自動で終了して VRAM とメモリを返します。記録は `kkmotionbricks-kimodo.log` に残ります。
- 別の場所に入れた場合は、環境変数 `MOTIONGEN_KIMODO` か `start.cmd --kimodo <フォルダ>` で指定します。
- 調べもの用に、`start.cmd --dump <フォルダ>` で、受け取った依頼と返した結果を 1 回ごとに JSON で保存できます。
- モデルは Hugging Face から Windows の curl で落とします。Python の `huggingface_hub` は、ウイルス対策ソフトが HTTPS を検査しているパソコンで証明書の確認に失敗したため、使っていません。
- 仕上げの補正(足のすべりを直し、キーの位置に合わせる)に使う C++ の部品は、MMD-AINakawari 0.8.0 の配布物に入っている組み立て済みのものを取り出して使います(SHA-256 を確かめます)。自分で組み立てるには CMake とコンパイラが要ります。

### 自由な英文(Llama 3、任意)

```powershell
server\install.cmd -Kimodo -Llama
```

英文を数値に直す Llama 3 を足すと、パネルの英文の欄に好きな英文を書けるようになります。`C:\motiongen\kimodo` の `text_encoder` にモデル(GGUF、約 8GB)、`llamacpp` に [llama.cpp](https://github.com/ggml-org/llama.cpp) の公式 CPU 版を入れます。Kimodo を導入済みなら `-Llama` だけでも足せます。

- **Built with Meta Llama 3.** `-Llama` を付けて実行すると、[Meta Llama 3 Community License](https://huggingface.co/fernandotonon/Llama-3-LLM2Vec-8B-Kimodo-TextEncoder-GGUF/blob/main/LICENSE-Llama-3.txt) と[使い方の決まり](https://huggingface.co/fernandotonon/Llama-3-LLM2Vec-8B-Kimodo-TextEncoder-GGUF/blob/main/USE_POLICY-Llama-3.md)に同意したことになります。先に読んでください。ライセンスの文はモデルと同じフォルダにも置かれます。
- モデルは [fernandotonon/Llama-3-LLM2Vec-8B-Kimodo-TextEncoder-GGUF](https://huggingface.co/fernandotonon/Llama-3-LLM2Vec-8B-Kimodo-TextEncoder-GGUF)(Llama 3 と LLM2Vec を 8bit にしたもの)です。コミットで固定し、SHA-256 を確かめます。ダウンロードが途中で止まっても、もう一度実行すれば続きから始まります。
- **メモリを約 8GB 使うのは、初めての英文を読む間だけです。** Llama 3 は CPU で動き、初めての英文が来たときだけ起動します。読み取った結果は `bridge/kimodo/work/text_cache` に保存され、同じ英文は次から Llama 3 を使いません。サーバーは、読み終えた生成のすぐあとに Llama 3 を止めます。
- 速さ(Ryzen 5 3600、メモリ 16GB、スタジオは起動していない状態): 初めての英文は Llama 3 の起動に 3〜6 秒、読み取りを含めた生成が 9〜13 秒(3 秒の動き)。同じ英文の 2 回目は約 5 秒です。スタジオを開いた状態でも Llama 3 の起動は 3〜7 秒でしたが、その間の空きメモリは 1GB を切りました。メモリが足りないと、起動が数分に延びることがあります。

## サーバーの作り

- ポートは 8768 です。モデルのプロセスは 9562 番台(MotionBricks)と 9572 番台(Kimodo)を使います。どれも `127.0.0.1` だけで待ち受けます。
- ブラウザからの呼び出しを許可する応答ヘッダー(CORS)は付けません。呼ぶのはプラグインだけなので、Web ページからは使えないようにしています。
- SOMA の骨格は `data/somaskel30.json` を読みます。プラグインに埋め込むものと同じファイルです。
- 64KB を超える応答は 8KB ずつ送り、クライアントが接続を閉じるのを最大 5 秒待ってから閉じます(0.3.1)。開発機で、大きな応答が途中で切れることがあったためです。
- 導入スクリプトは既定で TensorRT を入れません。TensorRT 入りの環境もそのまま使えます。

## 構成

| ファイル | 役割 |
|---|---|
| `server.py` | HTTP の口(標準ライブラリのみ)。`GET /status`、`POST /generate`、`GET /samples`、`POST /kimodo`、`POST /cancel`、`POST /shutdown` |
| `start.cmd` | MotionBricks の Python で `server.py` を起動する |
| `install.cmd`、`install.ps1` | MotionBricks、モデル、Python 環境を導入する。`-Kimodo` で Kimodo も、`-Llama` で自由な英文も |
| `bridge/mb_gen.py` | MotionBricks を呼ぶ橋渡し。MMD-AINakawari から無改変で取り込み(MIT-0) |
| `bridge/mb_ort.py` | 推論を ONNX Runtime(CPU / DirectML)で行う差し替え。同上 |
| `bridge/ort-motionbricks.txt` | ONNX Runtime の版と sha256 を固定した一覧。同上 |
| `bridge/kimodo/tools/` | Kimodo を呼ぶ橋渡し(`kimodo_gen.py`)と、その部品(`kimodo_ort.py`、`gguf_text.py`)。MMD-AINakawari 0.8.0 から無改変で取り込み |
| `bridge/kimodo_serve.py` | Kimodo の橋渡しを起動する。Llama 3 との通信だけを差し替える(理由はファイルの先頭) |
| `bridge/kimodo/mmd_ainakawari/` | サンプルの英文(`prompt_samples.txt`)と、その読み取り結果(`text_cache/`)。同上。フォルダの形は橋渡しが決めているので変えない |
| `bridge/kimodo/installer/` | Kimodo の環境に入れる部品の版と sha256 を固定した一覧。同上 |
| `tools/export_soma30.py` | MotionBricks の骨格から `data/somaskel30.json` を書き出すスクリプト |

## ライセンス

- `bridge/` 直下の 3 ファイルは [MMD-AINakawari](https://github.com/BeamManP/MMD-AINakawari) v0.3.0(MIT-0、コミット `b4f2bcc`)のものです。編集せずに置いてあります。
- `bridge/kimodo/` は同じく MMD-AINakawari v0.8.0(コミット `8706c92`)のものです。編集せずに置いてあります。`text_cache/` は、サンプルの英文を Llama 3 で読み取った結果です。
- MotionBricks のコードは Apache-2.0、モデルは NVIDIA Open Model Agreement です。モデルは各自で取得し、その条件に従ってください。
- Kimodo のコードは Apache-2.0、モデル(`nvidia/Kimodo-SOMA-RP-v1.2`)は NVIDIA Open Model License です。仕上げの補正の部品には pybind11(BSD-3-Clause)と Eigen(MPL-2.0)が組み込まれていて、導入スクリプトがライセンス文を `kimodo\licenses` に置きます。
