# 第三者の著作物について

このプロジェクトに含まれる、ほかの人が作ったものの一覧です。

## 同梱しているもの

| 場所 | 元 | ライセンス |
|---|---|---|
| `server/bridge/mb_gen.py`、`mb_ort.py`、`ort-motionbricks.txt` | [MMD-AINakawari](https://github.com/BeamManP/MMD-AINakawari) v0.3.0(コミット `b4f2bcc`)。編集していません | MIT-0(`server/bridge/LICENSE.MMD-AINakawari`) |
| `server/bridge/kimodo/` | 同じく MMD-AINakawari v0.8.0(コミット `8706c92`)。編集していません。`mmd_ainakawari/text_cache/` は、サンプルの英文を Llama 3 の文章読み取りモデルで数値にした結果です | MIT-0(同上) |
| `data/somaskel30.json`(プラグインの DLL にも埋め込まれます) | NVIDIA [MotionBricks](https://github.com/NVlabs/motionbricks) の骨格(`motionbricks/assets/human/soma_base_skel_minimal_no_root.usd`)から、30 個の関節の名前、親子関係、基本姿勢の位置を書き出したもの(`server/tools/export_soma30.py`) | CC-BY-4.0(MotionBricks の LICENSE が、アセットに適用すると定めているもの)。Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES |

## 同梱していないもの

次のものは配布物に含まれません。導入スクリプト(`server/install.cmd`)が、利用者のパソコンへ配布元から直接ダウンロードします。それぞれのライセンスに従って使ってください。

| もの | ライセンス |
|---|---|
| MotionBricks のコード | Apache-2.0 |
| MotionBricks のモデル | NVIDIA Open Model Agreement |
| Kimodo のコード(`-Kimodo` を付けたとき) | Apache-2.0 |
| Kimodo のモデル `nvidia/Kimodo-SOMA-RP-v1.2`(同上) | NVIDIA Open Model License |
| Llama 3 の文章読み取りモデルと llama.cpp(`-Llama` を付けたとき) | Meta Llama 3 Community License と利用規定 / MIT |
| Python の部品(PyTorch、ONNX Runtime など) | それぞれのライセンス |

詳しくは [server/README.md](server/README.md) の「ライセンス」を見てください。

## ゲームのデータ

コイカツ / コイカツサンシャインのデータは含みません。キャラクターの骨格は、プラグインが実行時に、利用者のゲームのファイルから読み取ります。

プラグインは、ビルドのときに BepInEx、Harmony、Newtonsoft.Json とゲームのアセンブリを参照しますが、どれも同梱していません。
