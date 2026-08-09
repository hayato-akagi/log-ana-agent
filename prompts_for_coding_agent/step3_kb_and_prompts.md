# Step 3: ナレッジベースと RCA手法プロンプト

Step 2完了が前提。DESIGN.md 8章 と app/src/tools/README.md を読むこと。

## 実装対象
1. ナレッジベース取り込み — テキストファイルを段落単位でチャンク分割し、index_db のチャンク索引（FTS5）に登録。(ファイル名, チャンク位置) を保持
2. `app/src/tools/kb_search.py` — キーワード検索ツール。返り値はチャンク原文の抜粋＋出典。LLM要約は証拠経路に入れない（一覧用見出しのみ可）
3. `app/src/agent/prompts/` — 残りのRCA手法プロンプトを作成：5whys / fishbone / fault_tree / ecfc
   - 1手法1ファイル、内部名＝表示名
   - ツール定義は全手法で共通（比較実験のためツールは固定）

## 完了条件
- KB検索がReActのActionとして呼べる
- 5手法すべてがCLIから切り替えて実行できる
