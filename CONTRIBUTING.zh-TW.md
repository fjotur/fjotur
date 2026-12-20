[English](CONTRIBUTING.md)

# 參與貢獻

歡迎在這個專案的授權，也就是 Apache License 2.0（見 `LICENSE`）下貢獻。你的貢獻依照該授權第 5 條的規定，以它授權；不需要另外簽任何貢獻者協議。

## 小的修改與大的修改

小的修改，例如錯字、文件更正或單純的 bug 修正，可以直接送 pull request。比較大的（新功能、支援新的一種硬體、改變引擎、傳輸格式或介面的運作方式，或任何要寫超過一兩天的東西），請先用 **Proposal** 表單開一個 issue，等維護者回覆之後再動手。引擎在每一種硬體上都要寫出一樣的字，所以看起來簡單的修改，可能需要不同的設計；先談過，你的工作就不必寫兩次。

## pull request 怎麼進來

先 fork `fjotur/fjotur`，在你那份 fork 的分支上改，再對 `main` 開 pull request。

Fjotur 在另一個 repo 裡開發，公開的 `main` 是從那裡產生的，所以 pull request 不會用 GitHub 的按鈕合併。維護者會讀過它，把裡面的 commit 帶進開發用的 repo，在那裡跑測試。之後你的 commit 會以你的名字出現在公開的 `main` 上，帶著你的簽署和這個 pull request 的連結；pull request 會關閉，並註明是哪些 commit。GitHub 上會顯示成已關閉，而不是已合併。

## 簽署（DCO）

每個 commit 都要帶一行 `Signed-off-by`，用來聲明 Developer Certificate of Origin 1.1（全文在 `DCO`，和 <https://developercertificate.org/> 上的一字不差）：這個修改是你寫的，或你有權依這份授權提交它。

    git commit -s

會用你的 `user.name` 與 `user.email` 加上這一行。信箱要和 commit 作者的一樣。依照該聲明的第（d）點，簽署會永久留在專案的歷史裡；用 GitHub 的 no-reply 地址也可以。

## 送出修改之前

- 跑和你改的地方有關的測試（`uv run pytest tests/<file>.py`）。
- 不是你自己寫的程式碼，只能在和 Apache 2.0 相容的授權下放進來，保留它的授權聲明，並在 pull request 裡註明。
- 程式碼、測試和 commit 訊息裡，不要有憑證、個人資料，或你自己機器上的路徑。
- `docs/` 裡的文件有兩種語言：英文在 `name.md`，繁體中文在 `name.zh-TW.md`，章節相同、順序也相同。改了其中一份，就在同一個 commit 裡改另一份。新文件兩種語言都要有。
