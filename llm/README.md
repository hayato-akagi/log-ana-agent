# llm/

llama.cpp サーバー（複数gguf対応、llama-swap経由）のコンテナ。

## 方針
- モデル(GGUF)はイメージに焼き込まず `models/` をボリュームマウントで渡す。複数ggufを置いてよい
- コンテナは `llama-server` を直接ではなく [llama-swap](https://github.com/mostlygeek/llama-swap) 経由で起動する。llama-swapはOpenAI互換の `/v1/chat/completions` 等のリクエストに含まれる `model` フィールドを見て、対応する `llama-server` プロセスをオンデマンドで起動・切り替える（常時メモリに乗るのは選択中の1モデル分のみ）
- どのggufをどんなmodel IDで公開するかは `llm/config.yaml` で管理する。モデルの追加はこのファイルへのエントリ追加だけでよく、Dockerfile/docker-compose.ymlの変更は不要
- GPU/CPU は docker-compose の profiles（`gpu` / `cpu`）でサービス定義を切り替える（`llm-gpu` / `llm-cpu`、どちらもネットワークエイリアス `llm` で公開）。`llm/config.yaml` は両方から同じものをマウントする（`cmd` 内の `llama-server` パス・modelsディレクトリは環境変数経由で解決するため、CPU/GPUで書き分ける必要がない）
- GPUを使うのはこのコンテナのみ。app側はCPUのみで動作する
- uv実行時はこのコンテナを使わず、ローカルビルドした llama.cpp サーバー＋llama-swapバイナリをホストで直接起動する（基本GPU）

## ビルド
- `Dockerfile`：CPU版（`debian:bookworm-slim` + build-essential/cmake、CUDAフラグ無し）。arm64ホストではgccにfp16 NEON組み込み関数のinlining関連の既知の非互換があり ggml-cpu のビルドに失敗するため、clangでビルドする（実機確認済み）
- `Dockerfile.cuda`：GPU版（`nvidia/cuda:*-devel-*` ベース、`-DGGML_CUDA=ON`）。ベースイメージのCUDAバージョンはホストのNVIDIAドライバに依存するため、GPU起動に失敗する場合はタグを調整すること
- どちらもマルチステージ化はせず、ビルドに使ったイメージのままサーバーを動かす（ランタイム共有ライブラリの取りこぼしを避けるため、イメージサイズより確実性を優先）
- どちらも `llama-server` ビルド後に [llama-swap のリリースバイナリ](https://github.com/mostlygeek/llama-swap/releases)を取得して `/app/llama-swap` に置く。アーキテクチャは`uname -m`で判定（buildkitの`TARGETARCH`は使わない。ビルダー次第で未設定になるため未使用にした）。バージョンは `LLAMA_SWAP_VERSION` build argで固定している（`Dockerfile.cuda`のCUDAタグと同様、更新時は明示的にbumpすること）

## config.yaml（llama-swap設定）
- `models:` 配下の各エントリがAPIリクエストの `model` フィールドで指定するID。`cmd` に `llama-server` の起動コマンドをそのまま書く
- パス類は環境変数マクロで解決する：`${env.LLAMA_SERVER_BIN}`（`llama-server`バイナリのパス）・`${env.MODELS_DIR}`（gguf群のディレクトリ）・`${env.LLM_CONTEXT_SIZE}`（`-c`）。docker-compose実行時はdocker-compose.ymlのenvironmentで、uv/ホスト実行時は起動前にシェルでexportして渡す（下記「uv実行時」参照）。未設定だとllama-swapの起動時にエラーになる
- GBNF文法ファイルの受け渡しは不要：文法制約（ReActのツール呼び出し・形式判定）はリクエストごとに `grammar` フィールドとしてインラインで送信する（`app/src/agent/llm_client.py`、llama.cppサーバーのOpenAI互換エンドポイントの拡張フィールド）。サーバー起動時に文法ファイルを指定する必要はない

## uv実行時（ホストで直接動かす。本番想定）
llama-swapはGoの単一バイナリでPython/uvとは無関係。llama.cppと同じ並びでホストに直接置く。

```bash
# 1. llama.cpp をローカルビルド（初回のみ。README.md「uvで動かす」参照）

# 2. llama-swap を導入（バイナリを1つ置くだけ。Homebrewでも可: brew install llama-swap）
curl -fsSL "https://github.com/mostlygeek/llama-swap/releases/download/vLATEST/llama-swap_LATEST_darwin_arm64.tar.gz" \
  | tar -xz -C /usr/local/bin llama-swap
# ダウンロードURLのバージョン・OS/archは https://github.com/mostlygeek/llama-swap/releases を確認して置き換える

# 3. 環境変数を設定して起動（コマンドはREADME.md「uvで動かす」の手順2が正典）
```

`LLAMA_SERVER_BIN` / `MODELS_DIR` / `LLM_CONTEXT_SIZE` の export と `llama-swap` の起動コマンド、
および appの `LLM_BASE_URL` を触らなくてよい理由は、リポジトリ直下の README.md にまとめてある。
