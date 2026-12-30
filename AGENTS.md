# AGENTS.md

tiny-harness：Python 輕量級 agent harness，讓模型呼叫使用者寫的 Python 函式，並以 hook 擴充。

## 指令

- 安裝：`uv sync --locked`
- 合入前：`uv run scripts/check.py`，結束碼必須為 0。
- 單一測試檔：`uv run pytest tests/test_core.py`

## 結構

| 檔案 | 職責 |
|---|---|
| `tiny/core.py` | 迴圈與工具執行 |
| `tiny/schema.py` | 型別提示轉 JSON Schema、參數檢查與轉換；不得匯入 `core.py` |
| `tiny/models.py` | OpenAI 相容伺服器 |
| `tiny/risk.py`、`tiny/plugins.py` | 風險標記、審批、context 與輸出上限 |
| `tiny/chats.py` | 對話存檔與讀回 |
| `tiny/text.py` | 工具呼叫的文字呈現 |
| `tiny/__main__.py` | 指令列、純文字對話、打包 |
| `tiny/ui.py`、`tiny/view.py` | 全螢幕介面；`ui` 匯入 `view`，不可反向 |

## 規則

- 分支 `<帳號>/<類型>/<主題>`，從 `develop` 開出；提交 `<Type>: <繁中描述>`，Type 限 `Feat`、`Fix`、`Refactor`、`Docs`、`Test`、`Chore`。
- 提交與 PR 不加代理署名。推送、發布與改寫歷史前先詢問。
- 不讀取、不輸出 `.env.*` 與憑證。
- 新增依賴、變更設定或權限前先詢問。
- 核心只做迴圈、工具、hook 與模型介面；具體工具、儲存與多代理由使用者以現有介面擴充。
- `tiny/` 只用函式，不定義 class；支援 Python 3.9。
- 只有 `ui.py` 與 `view.py` 可匯入 prompt_toolkit；其他檔案匯入它時，要在 `pack()` 排除。
- `README.md`、`README.zh-TW.md`、`README.zh-CN.md` 與 `README.ja.md` 同步更新。
