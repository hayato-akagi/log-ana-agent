# Device Log RCA Agent

装置ログ（複数コンポーネント、zip形式、形式混在・大規模）を対象に、ローカルLLM＋ReActループで原因究明を行うエージェント。詳細な仕様・データフロー・設計原則は [DESIGN.md](./DESIGN.md) を参照。

> **Status**: Step 1〜5実装済み。実機LLM（llama.cpp、コンテキスト4096）で25セッション実行済みだが、
> **調査を完走（`completed`）できたセッションはまだ無い**。既知の課題は [下記](#既知の課題実機実行から) を参照。

## 特徴
- ReActループによる芋づる式のログ調査（人間の調査過程をトレースとして可視化）
- ログのオンデマンド正規化：開くと判断したファイルのみLLMが形式判定（構造化/定形/自由記述）してパース
- 前処理はLLM不使用の軽量マニフェストのみ（優先順位付け専用。足切りには使わない）
- RCA手法（5 Whys／フィッシュボーン／FTA／ECFC＋対照群の no-method）をシステムプロンプトとして切り替え・比較
- 証拠は常に「ファイル名・行番号」まで追跡
- 装置固有情報・過去事例のナレッジベース（簡易キーワード検索、チャンク原文を証拠として返す）
- フィードバック（評価＋コメント）を使用RCA手法と紐付けて管理画面で集約

## 構成

- `app`：Streamlit UI＋エージェント本体（一般ユーザー画面／管理画面を別ポートで提供）
- `llm`：llama.cpp サーバー（推論のみGPUを使用。Compose profilesでGPU/CPU切り替え）を llama-swap 経由で公開し、複数gguf間をオンデマンド切り替え

## Docker Composeで動かす

### 前提条件
- Docker / Docker Compose
- GPU利用時：NVIDIA Container Toolkit
- ローカルにモデルファイル（ボリュームマウント用）

### モデルの配置
```
llm/models/ 以下にモデルファイル（GGUF、複数可）を配置（ボリュームマウント対象）し、
llm/config.yaml の models: にエントリを追加する（llm/README.md参照）
```

### 環境変数
```bash
cp .env.example .env
# .env を編集し、LLM_MODEL に llm/config.yaml で登録したモデルIDのいずれかを設定する（デフォルトモデル）
```

### 起動（GPU）
```bash
docker compose --profile gpu up --build
```

### 起動（CPU）
```bash
docker compose --profile cpu up --build
```

### アクセス
- 一般ユーザー画面：`http://localhost:8501`
- 管理ユーザー画面：`http://localhost:8502`

## uvで動かす

### 前提条件
- uv
- llama.cpp をローカルビルド済み（GPU利用が基本）
- llama-swap（`brew install llama-swap` またはリリースバイナリ。複数gguf間のオンデマンド切り替えを担う。詳細は `llm/README.md`）

### 手順
```bash
# 1. llama.cpp をローカルビルド（初回のみ。CPUのみの場合は -DGGML_CUDA=ON を外す）
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release -j
cd ..

# 2. llama-swap 経由で llama.cpp サーバーを起動（別ターミナル。ポート8080がデフォルト）
# llm/models/ 配下のgguf群は llm/config.yaml にモデルIDとして登録済み（追加はそのファイルを編集するだけ）
export LLAMA_SERVER_BIN="$(pwd)/llama.cpp/build/bin/llama-server"
export MODELS_DIR="$(pwd)/llm/models"
export LLM_CONTEXT_SIZE=4096
llama-swap --config llm/config.yaml --listen localhost:8080

# 3. app を起動（さらに別ターミナル）
cd app
uv sync
uv run streamlit run src/ui/general.py --server.port 8501
uv run streamlit run src/ui/admin.py --server.port 8502
```
uv実行時はLLM接続先を明示する必要はない（`LLM_BASE_URL` は未設定時 `http://localhost:8080/v1` にデフォルトする）。llama-swapを別ホスト/別ポートで動かす場合のみ環境変数で上書きする。

## 使い方（概要）
1. RCA手法を選択（対象ユーザーはエンジニア想定のため手法名をそのまま提示）
2. 調査対象のzip（上限5GB）、必要に応じて装置固有情報・過去事例のテキストをアップロード
3. 調査起点ファイルを指定して調査開始
4. 結果 → 根拠 → 分析トレースの順で確認（各セクションの中身は DESIGN.md §4 が正典。分析トレースは
   各ステップをアコーディオンで開くと送信プロンプト全文・LLM応答まで見られる）
5. フィードバック（評価・コメント）を送信

## 既知の課題（実機実行から）

`app/data/runs/` に残る25セッション（llama.cpp、`n_ctx=4096`）の実測。設計上の想定と実機の挙動が
乖離している箇所であり、次に着手すべきはここ。

| 課題 | 実測 | 状態 |
|---|---|---|
| 調査が完走しない | `completed` **0/25**。内訳は `inconclusive_duplicate` 16 ／ `error` 5 ／ `running` 3 ／ `inconclusive_step_limit` 2 | 未解決 |
| **手法の記録ツールが呼ばれない** | `record_why` 等（現在は `record_link`）を1回でも呼んだセッションが **0/23**（no_method除く）。結果として `method_progress` の効き方（進捗ヒント・終了却下・連鎖の添付）は実機で未発火 | 未解決（2フェーズ化で、手法ありは記録しないと先へ進めない構造にしたが、実機では未検証） |
| 同一ツールの反復で打ち切り | `time_window` 等をわずかに変えながら同じ観測を繰り返し、重複ストライク上限に到達するのが最多の終了理由 | 未解決 |
| 応答不正でセッションが即死 | `{"tool_input": {"}} ))} ))} …` のような繰り返しループが出力上限まで走り、文字列の途中で切れた壊れたJSONが返る。1回でも起きるとその場で `error` 終了し、収集済みの証拠ごと失われていた | **修正済**（文法で文字列長を有界化して繰り返しを止め、不正応答は投げ返して再試行、連続超過時のみ暫定診断つきで打ち切る） |
| 打ち切り時に診断が空になる | 打ち切り後の暫定診断が **18/18セッションで生成されず**、UIに「診断結果を生成できませんでした」とだけ表示されていた。原因は、暫定診断のリクエストがコンテキスト上限を超えて400エラーになり、例外が無言で握り潰されていたこと（トレースに記録すら残らない） | **修正済** |
| コンテキスト溢れ | `request (7842 tokens) exceeds the available context size (4096 tokens)`。初期観測が全リクエストに固定で載り続け、実測で4,127字を占有していた | **緩和**（初期観測を構造保持のまま上限内に間引き。実測 3,885→1,551字） |
| **図が出ない（連鎖0本）** | 出力トークン上限512に当たり、連鎖推定（`record_links`）が2本目の `effect_file` を書いている途中でJSONごと切れ、記録0本＝図なしのまま機械的な暫定診断に落ちていた。同じ上限で直後の finish も切れていた | **修正済**（複数要素を書く呼び出しの予算を分離：`summary_completion_tokens`。あわせて連鎖推定を「最大5本・reason 40字以内」に制限）。実機では未検証 |
| `tool_input` の形で調査が落ちる | `'list' object has no attribute 'get'` で調査全体が例外終了。文法が縛るのは3キーと tool名までで `tool_input` の中身は任意のJSON値であり、モデルは `{"links": [...]}` ではなく配列そのものを返していた（上の切断が直るまで表面化しなかった） | **修正済**（`_proposed_links` が両方の形を読む。非オブジェクトの `tool_input` は却下して投げ返し、`is_valid_finish` も形から確かめる） |
| **結論が書けずに終わる** | `finish` の `tool_input` を配列/文字列で返し、3回差し戻しても直せずに結論なしで終了（そのときの thought には答えが書いてあった）。加えて `  \n  \n …` の空白ループが出力上限まで走り、JSONが始まる前に切れる | **修正済**（`finish` の payload 形状を文法で強制。`ws` も有界化）。実機では未検証 |
| なぜなぜ分析が浅い | 5whys が `min_depth=4` に届いた瞬間に `end_chain` を出して探索終了（実測 depth=5） | **修正済**（終了条件を段数から「起点より前に未接続の異常行が残っているか」に変更。`min_depth` は「辺1本」の下限としてのみ残す）。実機では未検証 |
| **結論が英語で返る** | ログ本文が英語のとき、プロンプト全体は日本語でも `root_cause`/`summary`/`solution` まで英語で返る事例が観測された。直前の文脈（英語のログ行）に引っ張られるとみられる | **修正済**（`rca_finish.JAPANESE_OUTPUT_INSTRUCTION` を、自由記述を書かせる全システムプロンプト——フェーズ1・フェーズ2・explain_nodes・因果推定・打ち切り時再依頼・形式判定——に個別に追加）。実機では未検証 |
| **図がまるごと出ない** | `record_link` が1度も呼ばれず、打ち切り後の連鎖推定（`record_links`）も **提案0本**で終わったセッションが実在した（`inferred_chain: true, proposed: 0, recorded: 0`）。`causal_chain` が無いまま `evidence_only_llm` 経由でテキストの結論だけが返り、結果画面は図のセクションごと省いていた | **修正済**（`causal_chain` が無くても `evidence` から因果を主張しない図を出す：`build_evidence_only_mermaid`）。連鎖推定が0本になる根本原因（上表「手法の記録ツールが呼ばれない」と同根）は未解決 |

打ち切り時は**必ず**「最も確からしい起因＋その判断理由＋根拠行」を返すようになった（`agent/fallback_diagnosis.py`）。
どの内部経路で組み立てたかは結果に書かない（`diagnosis_source` として管理画面から辿る）。

調査は2フェーズ構成（連鎖構築 → 根本原因推定）で、成果物は全手法共通の「ログ行どうしの因果グラフ」に
揃えてある（`agent/causal_chain.py`）。ただしこの構成も、擬似LLMクライアントによる自動テストでは
全経路を検証済みだが、**実機での有効性は未確認**である。

## プロジェクト構成
```
device-log-agent/
├── docker-compose.yml           # app / llm(gpu|cpu profiles)
├── .env.example                 # LLM_MODEL 等（コピーして .env に）
├── README.md
├── DESIGN.md                    # 詳細設計
├── prompts_for_coding_agent/    # コーディングエージェント用の段階的プロンプト
├── llm/
│   ├── Dockerfile               # CPU版ビルド（llama-server + llama-swap）
│   ├── Dockerfile.cuda          # GPU版ビルド（llama-server + llama-swap）
│   ├── config.yaml              # llama-swap設定（モデルID→ggufの対応）
│   └── models/                  # モデル(GGUF、複数可)のボリュームマウント先
└── app/
    ├── Dockerfile
    ├── entrypoint.sh             # general(8501) / admin(8502) を1コンテナで起動
    ├── pyproject.toml           # uv管理
    ├── data/                    # 実行時state（KBライブラリ・フィードバック・トレース等）
    └── src/
        ├── ui/                  # Streamlit画面（general / admin）
        ├── agent/               # ReActループ・RCA手法プロンプト
        ├── tools/               # 観測ツール・ナレッジベース検索
        ├── ingest/              # zip展開・マニフェスト・オンデマンド正規化
        └── storage/             # SQLiteインデックス・トレース・フィードバック
```

各ディレクトリの役割と実装方針は、それぞれの配下の `README.md` を参照。

## セッションデータの保存場所

調査1回ごとのデータは `app/data/runs/<zip名>_<run_id>/` に保存される。
`docker-compose.yml` が `./app/data:/app/data` をバインドマウントしているため、Docker実行時もホストの `./app/data/runs/` からそのまま参照できる。

```
app/data/runs/demo_1a2b3c4d/
├── demo.zip          # アップロードされたzip（元のファイル名で保存）
├── extracted/        # zipの展開結果
├── manifest.json     # ファイル一覧マニフェスト
├── index.sqlite3     # 行インデックス・KB検索用DB
└── trace.sqlite3     # セッション・ReActトレース・フォーマット判定ログ
```

共有ナレッジベースは `app/data/kb/`、フィードバックは `app/data/feedback.sqlite3` に保存される。
