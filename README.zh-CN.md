<div align="center">
  <img width="100%" src="assets/banner.svg" alt="tiny-harness">
  <h3>够小，才敢套在 AI 身上的 harness。</h3>
  <p>
    <a href="README.md"><img src="https://img.shields.io/badge/English-555555?style=for-the-badge" alt="English"></a>
    <a href="README.zh-TW.md"><img src="https://img.shields.io/badge/%E7%B9%81%E9%AB%94%E4%B8%AD%E6%96%87-555555?style=for-the-badge" alt="繁體中文"></a>
    <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-FF5A1F?style=for-the-badge" alt="简体中文"></a>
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

tiny-harness 是一个开源的 Python 轻量级 agent harness，专为新手和想读懂底层循环的开发者设计。大语言模型本身只会输出文字，agent harness 则是套在模型外面的执行层：把你的 Python 函数注册为工具、执行模型选中的调用、再把结果返回给模型，直到得出最终答案。

只要会写 Python 函数就能开始，不需要重型框架或付费 API。tiny-harness 可接入任何 OpenAI 兼容服务，本地或云端都行，以下以本地 Ollama 模型为例（无需 API 密钥，不产生账单）；支持 `@safe` 自动执行与 `@danger` 审批拦截；完整的执行循环位于 [core.py](tiny/core.py)（不到 300 行），可以从头读到尾。

<p align="center"><img width="720" src="assets/demo.svg" alt="一个查询服务状态的函数，保存后就能用聊天的方式操作"></p>

## 跑起来

装好 Python 3.9 以上版本和 [Ollama](https://ollama.com)，下载这个项目，在项目下新建 `ops.py`：

```python
def check(service: str) -> str:
    """查询服务状态。"""
    return "挂了" if service == "checkout" else "正常"
```

```bash
ollama pull qwen3:8b  # 约 5 GB
python3 -m tiny qwen3:8b --tools ops.py
```

问它，按 `y` 让它去查：

```text
checkout 还好吗？
```

## 拉一下试试：危险操作先审批

没有标记的函数，每次都会问。加上 `@safe` 就直接运行，`@danger` 可以写条件。在 `ops.py` 里再加一个会重启服务的函数，只有 staging 能直接动手：

```python
from tiny import danger, safe


@safe
@danger(when=lambda args: args["env"] != "staging")
def restart(service: str, env: str) -> str:
    """重启服务，env 是 staging 或 production。"""
    return f"{service} 已在 {env} 重启"
```

接着在自己的程序里调用它，故意不给审批：

```python
from ops import check, restart
from tiny import openai_compat, run

run("checkout 挂了，重启 production", openai_compat("qwen3:8b"), tools=[check, restart])
```

```text
ValueError: these tools need approval: check (not marked), restart (safe/danger). Add the plugin approve([check, restart], ask), or mark harmless tools @safe
```

它不肯跑。补上审批再试一次：

```python
from ops import check, restart
from tiny import approve, openai_compat, run


def ask(name, args):
    return input(f"{name} {args} [y/n] ") == "y"


result = run(
    "checkout 挂了，重启 production",
    openai_compat("qwen3:8b"),
    tools=[check, restart],
    plugins=[approve([check, restart], ask)],
)
print(result["output"] or result.get("error", result["state"]))
```

## 加插件：记录每次工具调用

在 `ops.py` 末尾加上这段，每次调用工具都会记进 `audit.log`：

```python
def audit(name, args, result, ok):
    with open("audit.log", "a", encoding="utf-8") as f:
        print(name, args, "ok" if ok else "failed", file=f)


plugins = [{"after_tool": audit}]
```

能挂的位置有 `before_model`、`after_model`、`before_tool`、`after_tool` 和 `before_finish`。内置的审批和上下文清理也是这样写的，见 [plugins.py](tiny/plugins.py)。

`openai_compat` 也能换成你自己的函数：接收 `messages` 和 `tools`，返回一条消息。循环本身在 [core.py](tiny/core.py)。

## 安装

前面的步骤都不用安装。装了之后会有全屏界面，命令也缩短成 `tiny`，之后不必再下载项目。在放 `ops.py` 的文件夹里执行：

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows：.venv\Scripts\activate
pip install tiny-agent-harness
```

它会装在 `.venv` 文件夹里，不影响电脑上其他的 Python。打开新的终端时，先执行第二行再用 `tiny`。

## 其他用法

没有安装的话，把 `tiny` 换成 `python3 -m tiny`。

```bash
tiny qwen3:8b --tools ops.py --resume last         # 接着上次聊
tiny 模型 --tools ops.py --url 网址                # 其他 OpenAI 兼容服务，密钥放在环境变量 API_KEY
tiny qwen3:8b --tools ops.py --pack ops.pyz        # 打包成一个文件，用 python3 ops.pyz 运行
tiny --help
```

## 开发

用 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync --locked
uv run scripts/check.py
```

流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。维护者：[nangong5421](https://github.com/nangong5421)
