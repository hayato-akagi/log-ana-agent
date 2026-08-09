# Step 1: 前処理・正規化・インデックス基盤

DESIGN.md と app/src/ingest/README.md、app/src/storage/README.md を読んでから着手すること。

## 実装対象
1. `app/src/ingest/zip_handler.py` — zip展開と展開先管理
2. `app/src/ingest/manifest.py` — 軽量マニフェスト生成（LLM不使用）
   - メタ情報 / パスベースのコンポーネント推定 / 先頭末尾N行サンプル＋時間範囲概算 / レベル語カウント・行数概算
   - 推定失敗は "unknown" と明示するJSONスキーマにする
3. `app/src/storage/index_db.py` — SQLiteスキーマ定義（正規化ログテーブル＋FTS5）
4. `app/src/ingest/parsers/` — 共通スキーマ（timestamp, component, level, raw_message, source_file, line_no）への変換器。まずは構造化(JSON)と定形メッセージ(正規表現)の2種。形式判定のLLM呼び出し部分はインターフェースだけ切っておき、実装はStep 2

## 制約
- 大規模ログ前提：ファイル全体をメモリに載せない（ストリーム処理）
- 行番号は元ファイル基準で必ず保持
- pytest でパーサー・マニフェストの単体テストを付ける

## 完了条件
- サンプルzipを与えると、マニフェストJSONとSQLiteインデックスが生成される
