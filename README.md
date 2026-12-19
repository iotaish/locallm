# locallm

16GB 統合メモリ環境のローカルマシン向けに最適化した、自律エージェント型ローカル LLM CLI。

## 特徴

- ローカル推論サーバー（既定: Ollama、`LM Studio` 等 OpenAI 互換 API も指定可）を自動検出・起動
- ツール呼び出し（ファイル閲覧・作成・編集・コマンド実行）とリアルタイム推論トレース（思考 `[thought]`・ツール `[tool:...]`・トークン統計 `[stats ...]`）
- 限られたメモリ・コンテキスト向けに自動コンテキスト圧縮（既定 `32768` トークン）とツール出力上限（既定 `4000` トークン）を適用

## 使い方

```sh
# 対話モード（既定: ollama / 自動検出モデル）
locallm

# 単発プロンプト実行
locallm -p "このディレクトリの構成を要約して"

# モデルやワークスペース、コマンド自動許可を指定
locallm -m qwen3:8b -w . --allow-commands

# LM Studio や OpenAI 互換サーバーを利用
locallm -b lmstudio
locallm -b openai --base-url http://127.0.0.1:8080/v1 -m local-model

# 思考・ツール・統計表示やトークン上限の調整
locallm --no-thoughts --no-tools --compaction-tokens 16384 --tool-output-max-tokens 2000

# 利用可能なローカルバックエンドとモデル一覧
locallm status

# バージョン確認
locallm --version
```

## 主なオプションと環境変数

- `-b, --backend`: `ollama`（既定）/ `lmstudio` / `openai`
- `--base-url`: OpenAI 互換 `/v1` エンドポイント URL の上書き（リモート URL では自動起動しない）
- `--no-auto-start`: ローカル推論サーバーが停止していても自動起動しない
- `--fs-search`: ディレクトリ一覧・検索・ファイル探索ツールを有効化
- `--sandbox`: `run_command` 実行時に OS サンドボックスを有効化
- `--preview-chars`: ツール入出力トレースの最大表示文字数（既定 `240`）
- `-s, --system-prompt`: カスタムシステム指示の指定
- `OLLAMA_HOST`: Ollama の既定接続先（既定 `http://127.0.0.1:11434`）
- `LMS_BIN`: LM Studio CLI (`lms`) の実行パス上書き
