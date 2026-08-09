# コーディングエージェント用プロンプト（段階的）

各ステップを順に、1ステップずつ独立したタスクとして投げる。前ステップの完了条件を満たしてから次に進むこと。

1. step1_ingest_and_index.md — 前処理・正規化・インデックス基盤
2. step2_llm_and_react.md — LLM接続・形式判定・ReActループ・観測ツール
3. step3_kb_and_prompts.md — ナレッジベース・RCA手法プロンプト
4. step4_ui.md — Streamlit UI（一般／管理）
5. step5_docker_uv.md — Docker Compose / uv 実行環境

共通の指示（毎回プロンプトに含める）：
- DESIGN.md と該当ディレクトリの README.md を必ず読んでから実装する
- 証拠追跡（source_file, line_no）を全経路で失わない
- 大規模ログ前提でストリーム処理・インデックスクエリを守る
