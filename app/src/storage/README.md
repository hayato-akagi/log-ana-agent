# storage/

## index_db.py
- 正規化済みログのSQLiteインデックス（FTS5による全文検索を含む）
- ナレッジベースのチャンク索引も同居させる想定
- 生ログの都度スキャンを避け、ツールはすべてここへのクエリにする
- KBチャンクはチャンク位置を `line_no` としても返し、ログ行と `(source_file, line_no)` の出典契約を
  共有する。`kb_source_files()` / `kb_source_files_for()` は、結果画面が出典をログ由来・KB由来に
  描き分けるための唯一の手がかり（引用の形だけでは区別が付かないため）

## trace_store.py
- ReAct全トレースの保存：Thought/Action/Observation＋各ステップの送信プロンプト全文
- 形式判定の結果・根拠の別ログもここに保存
- セッションに使用RCA手法IDを紐付ける

## feedback_store.py
- 良し悪し評価＋自由記述コメント
- 使用RCA手法・該当セッション（トレース）と必ず紐付けて保存
