# 參與開發

安裝與啟動見 [README.zh-TW.md](README.zh-TW.md)。參與者須遵守 [行為準則](CODE_OF_CONDUCT.md)，安全問題依 [SECURITY.md](SECURITY.md) 私下回報。

## 開發流程

1. 從最新的 `develop` 開 `<帳號>/<類型>/<主題>` 分支，例如 `member-a/feat/chat-search`、`member-b/fix/resume-last`。
2. 補上對應測試；修正缺陷時，附修改前失敗與修改後通過的結果。
3. 合入前執行 `uv run scripts/check.py`，結束碼必須為 0。
4. 向 `develop` 提出 PR，填寫範本的每個欄位。
5. CI 通過並經維護者確認後，以 Rebase and merge 合入。

`main` 只放 stable 版本，由維護者從 `develop` 快進，不直接推送。

## 提交訊息

格式為 `<Type>: <繁中描述>`，Type 限 `Feat`、`Fix`、`Refactor`、`Docs`、`Test`、`Chore`。

```text
Fix: 修正空的存檔使 --resume last 失效
Docs: 補齊本機安裝步驟
```

## 環境變數

程式只讀取終端機已設定的 `API_URL` 與 `API_KEY`，不會載入 `.env` 檔。變數的增減同步更新 `.env.development.example`；實際的 `.env.*`、憑證與個人設定不得提交。

## 版本發布

版號採用 SemVer，唯一來源是 `VERSION`；`0.x` 期間，破壞相容的變更升 MINOR。發布前在 `CHANGELOG.md` 補上版號與日期。stable 的 tag 為 `vX.Y.Z`，建立後不移動、不重用。

推送 stable tag 後，由 `publish.yml` 檢查並發布到 PyPI。tag 必須與 `VERSION` 一致，且提交已在 `main`。

## 授權

提交的內容依 [LICENSE](LICENSE) 處理。
