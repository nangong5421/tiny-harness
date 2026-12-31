<div align="center">
  <img width="100%" src="assets/banner.svg" alt="tiny-harness">
  <h3>夠小，才敢套在 AI 身上的 harness。</h3>
  <p>
    <a href="README.md"><img src="https://img.shields.io/badge/English-555555?style=for-the-badge" alt="English"></a>
    <a href="README.zh-TW.md"><img src="https://img.shields.io/badge/%E7%B9%81%E9%AB%94%E4%B8%AD%E6%96%87-FF5A1F?style=for-the-badge" alt="繁體中文"></a>
    <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-555555?style=for-the-badge" alt="简体中文"></a>
    <a href="README.ja.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-555555?style=for-the-badge" alt="日本語"></a>
  </p>
  <p>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.9%2B-FF5A1F" alt="Python 3.9+"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-FF5A1F" alt="MIT license"></a>
    <a href="https://pypi.org/project/tiny-agent-harness/"><img src="https://img.shields.io/pypi/v/tiny-agent-harness?color=FF5A1F" alt="PyPI"></a>
    <a href="https://pepy.tech/projects/tiny-agent-harness"><img src="https://img.shields.io/pepy/dt/tiny-agent-harness?color=FF5A1F" alt="Downloads"></a>
  </p>
</div>

---

tiny-harness 是一個開源的 Python 輕量級 agent harness，專為新手與想讀懂底層迴圈的開發者設計。大語言模型本身只會輸出文字，agent harness 則是套在模型外面的執行層：把你的 Python 函式註冊為工具、執行模型挑選的呼叫、再把結果回傳給模型，直到得出最終答案。

只要會寫 Python 函式就能開始，不需要重型框架或付費 API。tiny-harness 可接任何 OpenAI 相容服務，本機或雲端都行，以下以本機 Ollama 模型為例（無 API 金鑰、無帳單）；支援 `@safe` 自動執行與 `@danger` 審批攔截；完整執行迴圈位於 [core.py](tiny/core.py)（不到 300 行），可從頭讀到尾。

<p align="center"><img width="720" src="assets/demo.svg" alt="一個查服務狀態的函式，存檔後就能用聊的操作"></p>

## 跑起來

裝好 Python 3.9 以上和 [Ollama](https://ollama.com)，下載這個專案，在專案下新增 `ops.py`：

```python
def check(service: str) -> str:
    """查詢服務狀態。"""
    return "掛了" if service == "checkout" else "正常"
```

```bash
ollama pull qwen3:8b  # 約 5 GB
python3 -m tiny qwen3:8b --tools ops.py
```

問它，按 `y` 讓它去查：

```text
checkout 還好嗎？
```

## 拉拉看：危險操作先審批

沒有標記的函式，每次都會問。加上 `@safe` 就直接跑，`@danger` 可以寫條件。在 `ops.py` 再加一個會重啟服務的，只有 staging 能直接動手：

```python
from tiny import danger, safe


@safe
@danger(when=lambda args: args["env"] != "staging")
def restart(service: str, env: str) -> str:
    """重啟服務，env 是 staging 或 production。"""
    return f"{service} 已在 {env} 重啟"
```

接著在自己的程式裡呼叫它，故意不給審批：

```python
from ops import check, restart
from tiny import openai_compat, run

run("checkout 掛了，重啟 production", openai_compat("qwen3:8b"), tools=[check, restart])
```

```text
ValueError: these tools need approval: check (not marked), restart (safe/danger). Add the plugin approve([check, restart], ask), or mark harmless tools @safe
```

它不肯跑。補上審批再試一次：

```python
from ops import check, restart
from tiny import approve, openai_compat, run


def ask(name, args):
    return input(f"{name} {args} [y/n] ") == "y"


result = run(
    "checkout 掛了，重啟 production",
    openai_compat("qwen3:8b"),
    tools=[check, restart],
    plugins=[approve([check, restart], ask)],
)
print(result["output"] or result.get("error", result["state"]))
```

## 加外掛：記錄每次工具呼叫

在 `ops.py` 最後加上這段，每次呼叫工具都會記進 `audit.log`：

```python
def audit(name, args, result, ok):
    with open("audit.log", "a", encoding="utf-8") as f:
        print(name, args, "ok" if ok else "failed", file=f)


plugins = [{"after_tool": audit}]
```

能掛的位置有 `before_model`、`after_model`、`before_tool`、`after_tool` 和 `before_finish`。內建的審批和 context 清理也是這樣寫的，見 [plugins.py](tiny/plugins.py)。

`openai_compat` 也能換成你自己的函式：收 `messages` 和 `tools`，回傳一則訊息。迴圈本身在 [core.py](tiny/core.py)。

## 安裝

前面的步驟都不用安裝。裝了之後會有全螢幕介面，指令也縮短成 `tiny`，之後不必再下載專案。在放 `ops.py` 的資料夾裡執行：

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows：.venv\Scripts\activate
pip install tiny-agent-harness
```

它會裝在 `.venv` 資料夾裡，不影響電腦上其他的 Python。開新的終端機時，先執行第二行再用 `tiny`。

## 其他用法

沒有安裝的話，把 `tiny` 換成 `python3 -m tiny`。

```bash
tiny qwen3:8b --tools ops.py --resume last         # 接著上次聊
tiny 模型 --tools ops.py --url 網址                # 其他 OpenAI 相容服務，金鑰放環境變數 API_KEY
tiny qwen3:8b --tools ops.py --pack ops.pyz        # 打包成一個檔案，用 python3 ops.pyz 執行
tiny --help
```

## 開發

用 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync --locked
uv run scripts/check.py
```

流程見 [CONTRIBUTING.md](CONTRIBUTING.md)。維護者：[nangong5421](https://github.com/nangong5421)
