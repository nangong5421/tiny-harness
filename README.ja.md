<div align="center">
  <img width="100%" src="assets/banner.svg" alt="tiny-harness">
  <h3>この小ささなら、AI に着けてみようと思えるハーネス。</h3>
  <p>
    <a href="README.md"><img src="https://img.shields.io/badge/English-555555?style=for-the-badge" alt="English"></a>
    <a href="README.zh-TW.md"><img src="https://img.shields.io/badge/%E7%B9%81%E9%AB%94%E4%B8%AD%E6%96%87-555555?style=for-the-badge" alt="繁體中文"></a>
    <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-555555?style=for-the-badge" alt="简体中文"></a>
    <a href="README.ja.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-FF5A1F?style=for-the-badge" alt="日本語"></a>
  </p>
  <p>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.9%2B-FF5A1F" alt="Python 3.9+"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-FF5A1F" alt="MIT license"></a>
    <a href="https://pypi.org/project/tiny-agent-harness/"><img src="https://img.shields.io/pypi/v/tiny-agent-harness?color=FF5A1F" alt="PyPI"></a>
    <a href="https://pepy.tech/projects/tiny-agent-harness"><img src="https://img.shields.io/pepy/dt/tiny-agent-harness?color=FF5A1F" alt="Downloads"></a>
  </p>
</div>

---

tiny-harness は、Python 製のオープンソースで軽量な agent harness です。初心者と、内部のループを理解したい開発者のために作られています。大規模言語モデルが単体で出力できるのはテキストだけです。agent harness はモデルの外側に着ける実行レイヤーで、Python 関数をツールとして登録し、モデルが選んだ呼び出しを実行して、最終的な答えが出るまで結果をモデルに返します。

Python の関数が書ければ始められます。重いフレームワークも有料 API も要りません。ローカルでもクラウドでも、OpenAI 互換のサービスならどれでも使えます。以下の例ではローカルの Ollama モデルを使います（API キー不要、課金なし）。`@safe` を付けた関数は自動で実行し、`@danger` を付けた関数は承認を待ちます。ループ全体は [core.py](tiny/core.py)（300 行未満）にあり、最初から最後まで読み通せます。

<p align="center"><img width="720" src="assets/demo.svg" alt="サービスの状態を調べる関数を 1 つ保存し、チャットで使う様子"></p>

## 動かす

Python 3.9 以降と [Ollama](https://ollama.com) をインストールし、このプロジェクトをダウンロードして、その中に `ops.py` を作ります。

```python
def check(service: str) -> str:
    """サービスの状態を調べる。"""
    return "停止中" if service == "checkout" else "正常"
```

```bash
ollama pull qwen3:8b  # 約 5 GB
python3 -m tiny qwen3:8b --tools ops.py
```

次のように質問し、`y` を押して実行を許可します。

```text
checkout は動いてる？
```

## 引っ張ってみる：危険な操作は承認してから

印のない関数は、呼び出しのたびに確認されます。`@safe` を付けるとそのまま実行され、`@danger` には条件を書けます。サービスを再起動する関数を `ops.py` に追加し、staging だけは確認なしで実行できるようにします。

```python
from tiny import danger, safe


@safe
@danger(when=lambda args: args["env"] != "staging")
def restart(service: str, env: str) -> str:
    """サービスを再起動する。env は staging か production。"""
    return f"{env} の {service} を再起動しました"
```

次に、自分のコードから呼び出します。承認はわざと渡しません。

```python
from ops import check, restart
from tiny import openai_compat, run

run("checkout が落ちた。production を再起動して", openai_compat("qwen3:8b"), tools=[check, restart])
```

```text
ValueError: these tools need approval: check (not marked), restart (safe/danger). Add the plugin approve([check, restart], ask), or mark harmless tools @safe
```

実行を拒否されました。承認を加えて、もう一度試します。

```python
from ops import check, restart
from tiny import approve, openai_compat, run


def ask(name, args):
    return input(f"{name} {args} [y/n] ") == "y"


result = run(
    "checkout が落ちた。production を再起動して",
    openai_compat("qwen3:8b"),
    tools=[check, restart],
    plugins=[approve([check, restart], ask)],
)
print(result["output"] or result.get("error", result["state"]))
```

## プラグインを足す：ツールの呼び出しを記録する

`ops.py` の末尾に次のコードを追加すると、ツールの呼び出しがすべて `audit.log` に記録されます。

```python
def audit(name, args, result, ok):
    with open("audit.log", "a", encoding="utf-8") as f:
        print(name, args, "ok" if ok else "failed", file=f)


plugins = [{"after_tool": audit}]
```

フックできる場所は `before_model`、`after_model`、`before_tool`、`after_tool`、`before_finish` です。組み込みの承認とコンテキストの整理も同じ方法で書かれています。[plugins.py](tiny/plugins.py) を見てください。

`openai_compat` は自作の関数に置き換えられます。`messages` と `tools` を受け取り、メッセージを 1 つ返す関数です。ループ本体は [core.py](tiny/core.py) にあります。

## インストール

ここまでの手順にインストールは必要ありません。インストールすると全画面のチャットと短い `tiny` コマンドが使えるようになり、プロジェクトのダウンロードも不要になります。`ops.py` のあるフォルダで実行します。

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install tiny-agent-harness
```

`.venv` フォルダの中に入るので、ほかの Python 環境には影響しません。新しいターミナルを開いたときは、2 行目を実行してから `tiny` を使います。

## その他の使い方

インストールしていない場合は、`tiny` を `python3 -m tiny` に読み替えてください。

```bash
tiny qwen3:8b --tools ops.py --resume last         # 前回のチャットを続ける
tiny MODEL --tools ops.py --url URL                # ほかの OpenAI 互換サービス。キーは環境変数 API_KEY に入れる
tiny qwen3:8b --tools ops.py --pack ops.pyz        # 1 つのファイルにまとめる。python3 ops.pyz で実行
tiny --help
```

## 開発

[uv](https://docs.astral.sh/uv/) を使います。

```bash
uv sync --locked
uv run scripts/check.py
```

手順は [CONTRIBUTING.md](CONTRIBUTING.md) にあります。メンテナー：[nangong5421](https://github.com/nangong5421)
