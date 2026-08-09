# samples/

CLI（`app/src/cli.py investigate`）を手動実行するための規約。

- サンプルzipはここに置く。gitignore対象（このREADME以外）。実際の装置ログをコミットしないこと。
- 実データのサンプルは同梱していない。代わりに、複数コンポーネント・複数形式混在の疑似デモzipを生成できる：

  ```bash
  python3 app/samples/generate_sample_zip.py --out app/samples/demo.zip
  ```

  定形ログ（`logs/network.log`、`logs/sensor/sensor.log`）、JSON Lines形式のログ（`logs/agent_events.json`）、
  自由記述ログ（`logs/gateway_notes.txt`）を混在させた小さなzipを生成する。3種の形式判定とコンポーネント横断の
  相関確認を一通り試せる内容になっている。

- 実際のllama.cppサーバーに対する手動実行（`LLM_BASE_URL`が`http://localhost:8080/v1`以外の場合は設定すること）：

  ```bash
  python3 app/src/cli.py investigate \
    --zip app/samples/demo.zip \
    --entry-file logs/network.log \
    --rca-method no_method
  ```

  実行するとセッションIDとステータス、`trace.sqlite3`のパスが表示される。そこにはそのセッションの
  Thought/Action/Observationの全トレース（各ステップで実際にLLMへ送信したプロンプト全文を含む）が保存されている。

- 自動テストは同じ`investigate()`のコードパスを、スクリプト化した（実サーバー不要の）擬似LLMクライアントで
  検証している。全RCA手法について、記録ツール呼び出し→finishゲート通過までを通す。
- 実機LLMでの実行結果は`app/data/runs/`に蓄積されており、現時点の傾向はルートREADMEの「既知の課題」を参照。
