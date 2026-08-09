# Step 5: Docker Compose / uv 実行環境

Step 4完了が前提。ルート README.md と llm/README.md を読むこと。

## 実装対象
1. `docker-compose.yml`
   - app サービス（一般/管理の2ポート公開）
   - llm サービスを profiles で gpu / cpu の2定義（GPU版はNVIDIA Container Toolkit前提）
   - llm/models のボリュームマウント
   - 接続先URL等を .env で注入（.env.example を用意）
2. `llm/Dockerfile`（CUDA版/CPU版）、`app/Dockerfile`
3. uv 実行手順の整備 — pyproject.toml、ローカルビルドllama.cppへの接続手順を README に反映

## 完了条件
- `docker compose --profile gpu up` / `--profile cpu up` の両方で全機能が動く
- uv 手順で app が起動し、ローカルllama.cppに接続できる
