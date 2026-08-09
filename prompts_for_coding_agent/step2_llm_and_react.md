# Step 2: LLM接続・形式判定・ReActループ

Step 1完了が前提。DESIGN.md と app/src/agent/README.md を読むこと。

Step 1の出力
次の自然なステップ

Step 2 で LogFormatClassifier の実体（LLM 呼び出し）を実装して dispatcher に注入
index_db に時間窓・component 絞り込み用クエリ API を追加
サンプル zip を置くディレクトリ規約と CLI エントリポイントを追加して手動実行しやすくする

## 実装対象
1. LLMクライアント — llama.cppサーバー(OpenAI互換エンドポイント想定)への接続。接続先は環境変数（compose: サービス名 / uv: localhost）
2. 形式判定 — ファイルを開くActionの内部で小さいLLM呼び出しにより構造化/定形/自由記述を判定し、パーサーへ振り分け。判定結果・根拠は別ログに保存し、キャッシュして再判定しない
3. `app/src/agent/react_loop.py` — Thought/Action/Observationループ
   - ツール呼び出しはGBNF文法制約で構造的に強制
   - ステップ上限、重複ツール呼び出し検出
   - 各ステップの送信プロンプト全文を含む全トレースを trace_store に保存
   - セッションにRCA手法IDを紐付け
4. `app/src/tools/log_tools.py` — 観測ツール群（index_dbへのクエリ）
   - 時間窓×コンポーネント絞り込み / 集計 / 複数コンポーネント時刻突き合わせ / 前後文脈 / 検索（ヒット過多時は集計のみ）
   - 逃げ道ツール：全ファイル機械列挙
   - 返り値に必ず (source_file, line_no) を含める
5. `app/src/agent/prompts/` — no_method のシステムプロンプト1つだけ先に作成（ベースライン）

## 完了条件
- CLIからサンプルzip＋起点ファイル指定で調査が1周し、トレースがファイルに残る
