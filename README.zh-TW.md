[English](README.md)

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/mark-animated-dark.svg">
  <img alt="" src="docs/images/mark-animated-light.svg" width="96" height="96">
</picture>

<h1>Fjotur</h1>

<h3>把你的裝置連起來，跑任何一台單獨都跑不動的大型語言模型。</h3>

[![Release](https://img.shields.io/github/v/release/fjotur/fjotur)](https://github.com/fjotur/fjotur/releases/latest)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

[安裝](#安裝) · [快速開始](#快速開始) · [更新](#更新) · [功能](#功能) · [模型](#模型) ·
[運作方式](#運作方式) · [限制](#現況與已知限制) · [文件](#文件) · [參與貢獻](CONTRIBUTING.zh-TW.md)

</div>

---

Fjotur 把你手邊的電腦合成一組，一起跑同一個 AI 模型，例如一台 Mac 加一台有 NVIDIA 顯示卡的 Windows 電腦。每台只借出用不到的記憶體。在你自己的每一台電腦上，支援 OpenAI 格式的 app 都能接上。

## 安裝

一台電腦就能開始用：Apple 晶片的 Mac、Windows 電腦或 Linux 機器都可以。想跑更大的模型或更長的上下文，就在同一個網路上多接幾台。

在每一台 Mac 或 Linux 機器上（終端機）：

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

在每一台 Windows 電腦上（PowerShell；開著「[智慧型應用程式控制](docs/when-it-fails.zh-TW.md#安裝)」的還不能用）：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

不需要管理員權限，裝好會持續執行，並在瀏覽器打開網頁。要打 `fjotur` 指令，請開新的終端機視窗。[一步一步的說明](docs/install-guide.zh-TW.md)。

## 快速開始

先選**第一台**來建立運算池，最好是最常開著的那台，它關機或睡眠時，整個運算池都會停。在安裝程式打開的網頁上選一個模型，或在終端機執行：

```bash
fjotur pool create
```

它會挑放得下的最大的模型，第一次會先下載（0.6 到 5 GB），印出 `ready` 開頭的那一行就是好了。想用更大的就指定：`fjotur pool create --model Qwen/Qwen4-35B-A3B`。

要加入另一台電腦，先在第一台執行下面這行，再到另一台執行 `fjotur join`，貼上印出來的邀請碼：

```bash
fjotur invite macbook
```

在本機網頁的「對話」頁（`fjotur open`）問一個問題，有回答就好了。

從自己的程式問，你自己的任何一台都可以（位址和金鑰在那台的「API 存取」頁；1.12 之前加入的[要先打開](docs/install-guide.zh-TW.md#4-問問題)）：

```bash
curl http://127.0.0.1:<port>/v1/chat/completions \
  -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "<model>", "messages": [{"role": "user", "content": "Hello"}],
       "temperature": 0.8, "seed": 7}'
```

用 coding 工具接的話，執行下面這行；OpenCode 和 Codex 就把 `claude-code` 換成 `opencode` 或 `codex`（[各需要什麼、選哪個模型](docs/coding-tools.zh-TW.md)）：

```bash
fjotur connect claude-code --write --check
```

所有指令都列在 [docs/install-guide.zh-TW.md](docs/install-guide.zh-TW.md#常用的)。

## 更新

運算池裡的每一台都要更新。1.10.1 或更早的版本，請先從第一台開始，重跑一次[安裝指令](#安裝)；1.11.0 起，執行 `fjotur upgrade` 就好，先後順序不拘。不用重新邀請。要從機器上移除 Fjotur，請看[說明](docs/install-guide.zh-TW.md#從機器上移除)。

## 功能

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="本機網頁：Qwen4-35B-A3B 正在運算，40 層分在一台 Mac mini 和一台電腦的 NVIDIA 顯示卡上，下面有一批工作正在進行" src="docs/images/overview.png" width="800">
</picture>
</p>

- **把你的機器合成一個運算池**。模型按層切開，分給有空間的裝置：Mac、NVIDIA 顯示卡和處理器可以一起用。
- **平常在用的電腦也能借**。借出多少記憶體由你決定；你開全螢幕，或筆電在用電池時，它會自己停下來。
- **借記憶體的機器離開，回答照樣寫完**，只要其他台放得下它那一部分；第一台要一直開著。
- **一個端點**：支援 OpenAI、Anthropic 和 Ollama 的格式，也附了給代理用的 [MCP 伺服器](docs/mcp.zh-TW.md)。
- **整批工作一次交出去**：用一句指示處理很多份文件，或一張表的每一列，在網頁上或用 [OpenAI 的批次 API](docs/web-api.zh-TW.md) 都可以。
- **每一種裝置都寫出同樣的文字**。引擎用整數計算，所以同一個請求不管由哪些裝置來跑，文字都一樣（[比對過哪些](docs/models.zh-TW.md#同樣的文字實測過)）。
- **你的機器，你的網路**。機器之間的連線都有加密，不用在我們這裡開帳號，中間也沒有我們的伺服器。邀請碼就像鑰匙：加進來的機器看得到交給它處理的內容，所以只邀請你信任的機器。

## 能在哪些機器上跑

| 機器 | |
| --- | --- |
| Apple 晶片的 Mac | 支援 |
| 有 NVIDIA 顯示卡的 Windows 或 Linux | 支援：顯示卡與旁邊的處理器都能用 |
| 沒有 NVIDIA 顯示卡的 Windows 或 Linux，或 Arm 的 Linux | 支援，用處理器跑 |
| AMD 或 Intel 的顯示卡 | 還不行 |

一台 Mac mini（M4 Pro）加一張 RTX 4070 Ti，用 Qwen4-35B-A3B，讀約 6,200 個 token 的新提示要 34 秒，每秒寫 22 個 token。其他組合和量法在 [docs/models.zh-TW.md](docs/models.zh-TW.md#速度實測過)。

## 模型

| 模型（指令裡的名稱） | 下載 | 只用一台時，建議借出 |
| --- | --- | --- |
| `Qwen/Qwen3.6-35B-A3B` | 22 GB | 23.7 GiB |
| `Qwen/Qwen4-35B-A3B` | 30 GB | 21.4 GiB |
| `Qwen/Qwen4-35B-A3B-4bit`（同一個模型，從 4-bit 檔做的：更接近原始模型，也比較大） | 38 GB | 26.8 GiB |
| `ornith-ai/Ornith-1.5-35B-A3B`（ornith-ai 的模型；權重和 Qwen3.6-35B-A3B 最接近） | 22 GB | 24.2 GiB |
| `Qwen/Qwen3.8-27B` | 21 GB | 24.4 GiB |
| `Qwen/Qwen3.5-4B`（借得出 8.1 GiB 以上時的預設） | 4.9 GB | 6.8 GiB |
| `Qwen/Qwen2.5-0.5B-Instruct`（借得出不到 4.0 GiB 時的預設） | 0.6 GB | 2.5 GiB |
| `Qwen/Qwen2.5-1.5B-Instruct`（借得出 4.0 GiB 以上時的預設） | 1.8 GB | 3.7 GiB |
| `Qwen/Qwen2.5-14B-Instruct` | 15 GB | 16.2 GiB |
| `Qwen/Qwen2.5-32B-Instruct`（已退役：只供已經在用的運算池） | 33 GB | 35.1 GiB |

[分到幾台時要借得更多](docs/models.zh-TW.md#分到幾台時要借多少)，更長或更多段對話也是；「模型」頁會寫還差多少。Fjotur 用自己的整數檔，[很接近原始模型](docs/models.zh-TW.md#跟原始模型有多接近)但不完全相同，也不能載入你的 GGUF 檔。

## 運作方式

第一台接收請求，並決定模型的每一部分在哪裡跑。每台裝置放一段連續的層，請求依序流過它們。其他機器都是往外連到第一台，所以只有第一台需要連得到。其他細節在 [docs/architecture.zh-TW.md](docs/architecture.zh-TW.md)。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pool-dark.svg">
  <img alt="你的應用程式只跟一個端點講話；40 層模型的第 1 到 22 層在一台 Mac mini 的處理器上跑，第 23 到 40 層在一台電腦的 NVIDIA 顯示卡上跑，透過你自己的網路連在一起" src="docs/images/pool-light.svg" width="800">
</picture>

## 現況與已知限制

- **這個版本的已知問題**寫在[更新紀錄](CHANGELOG.zh-TW.md)裡它的版本底下，也寫了修好之前怎麼做。
- **模型**：只有表格裡的那些，只讀文字，讀不了圖片。
- **慢的是讀很長的新提示**。剛裝好的運算池常常[記不住對話](docs/host.zh-TW.md#記住對話)，這時每一輪都會整段重讀。
- **只用你自己的機器**。加入別人建立的運算池時，那台電腦看得到你問的內容；你如果打開指令工作（預設是關的），它也能在你的電腦上執行程式。
- **在家以外**連到運算池，目前需要 [Tailscale](docs/install-guide.zh-TW.md#用-tailscale)。
- **測試過的系統與驅動程式**，以及 Linux 桌機偵測不到什麼：[docs/install-guide.zh-TW.md](docs/install-guide.zh-TW.md#系統與驅動程式)。

## 會連到哪裡

不會有任何東西傳給我們：這個版本不收集任何使用統計。除了你自己的機器，它只會連到這些服務：安裝時是 GitHub、PyPI，有 NVIDIA 顯示卡時還有 `download.pytorch.org`；執行時是 Hugging Face，用來下載你選的模型，以及運算池有用到時的 Tailscale。指令工作也會到你指定的地方抓取你給它的輸入。

## 文件

每份文件都有繁體中文版和英文版（英文版在 `docs/<name>.md`）。

| 文件 | 內容 |
| --- | --- |
| [docs/install-guide.zh-TW.md](docs/install-guide.zh-TW.md) | 一步一步安裝，以及卡住時怎麼辦 |
| [docs/ai-setup.zh-TW.md](docs/ai-setup.zh-TW.md) | 給幫別人設定 Fjotur 的 AI 助理：要執行什麼、要問什麼、怎麼確認成功了 |
| [docs/architecture.zh-TW.md](docs/architecture.zh-TW.md) | 運算池是怎麼組成的：單元、配置、什麼在哪裡決定 |
| [docs/wire.zh-TW.md](docs/wire.zh-TW.md) | 機器之間的協定，一個訊框一個訊框地說明 |
| [docs/cores.zh-TW.md](docs/cores.zh-TW.md) | 每一種處理器上的整數引擎 |
| [reference/](reference/) | 整數模型的規格與參考實作 |
| [docs/mcp.zh-TW.md](docs/mcp.zh-TW.md) | 給代理用的 MCP 工具 |
| [docs/coding-tools.zh-TW.md](docs/coding-tools.zh-TW.md) | 讓 Claude Code、OpenCode 或 Codex CLI 用運算池當它們的模型：`fjotur connect` |
| [docs/host.zh-TW.md](docs/host.zh-TW.md) | 一台機器的設定檔（`host.toml`），以及運算池怎麼記住對話 |
| [docs/web-api.zh-TW.md](docs/web-api.zh-TW.md) | 本機網頁與它背後的 API |
| [docs/privacy.zh-TW.md](docs/privacy.zh-TW.md) | 什麼會留在你的機器上，以及別的成員的機器能看到什麼 |
| [docs/job-contract.zh-TW.md](docs/job-contract.zh-TW.md) | 指令工作：交出去的是什麼樣子，拿回來的是什麼 |
| [CHANGELOG.zh-TW.md](CHANGELOG.zh-TW.md) | 每一版改了什麼 |
| [docs/releases.zh-TW.md](docs/releases.zh-TW.md) | 版號怎麼定，以及發版時怎麼檢查、簽章 |

## 貢獻與安全

歡迎在同樣的授權下貢獻；每個 commit 都用 `git commit -s` 簽署。請看 [CONTRIBUTING.zh-TW.md](CONTRIBUTING.zh-TW.md)。問題與想法請發在這個儲存庫的 issues。想在公司裡用 Fjotur，可以從 [fjotur.com](https://fjotur.com/#pricing) 寫信給我們。要回報安全問題，請在這個儲存庫使用 GitHub 的私下漏洞回報，不要開公開的 issue；[SECURITY.zh-TW.md](SECURITY.zh-TW.md) 說明要附上什麼，以及哪些算數。

## 授權

這個儲存庫裡的程式碼與文件採用 [Apache License 2.0](LICENSE) 授權：引擎、在你自己的機器上跑一個模型的運算池、本機網頁、API 與 MCP 端點，以及你可以自己架的交會點。Fjotur 的名稱與標誌不在授權範圍內；請看 [NOTICE](NOTICE)。

我們承諾的：

- **引擎與個人運算池會一直是 Apache 2.0**。我們不會把這個儲存庫的程式碼改成更嚴格的授權。這也是為什麼我們只請貢獻者做 [DCO 簽署](CONTRIBUTING.zh-TW.md)，而不要求 CLA。
- **把你自己的機器合成運算池會一直免費**。這個版本為你擁有的機器做的事（運算池、本機網頁、相容 OpenAI 的端點、MCP 伺服器），不會從免費版拿掉再賣回給你。
- **你的機器，不用帳號**。把你自己的電腦合成運算池，不需要在我們這裡開帳號，也不需要我們的伺服器。不會有任何東西自動傳給我們；要不要分享你裝置的任何資訊，由你在看過內容之後自己決定。

另外分開的：

- **商業使用**程式碼，在 Apache 2.0 的條款下是允許的。授權涵蓋的是程式碼；它不給予名稱或標誌的任何權利，也不給予任何人的機器或我們經營的任何服務的權利。
- **名稱與標誌**。「Fjotur」與它的標誌代表這個專案，不隨程式碼授權。修改過的版本，或用這份程式碼做的產品或服務，需要有自己的名稱與標誌，也不能暗示它是官方的或經過我們認可。用文字直接說明它衍生自 Fjotur 是可以的。
- **付費服務**，如果哪天有的話（例如給團隊用的工具、在許多消費者機器上做裝置測試，或一個借出與借用閒置機器的網路），會是各自有條款的獨立產品。它們可能建立在這份程式碼上；把你自己的機器合成運算池永遠不需要它們。

授權聲明請看 [NOTICE](NOTICE)。

## 名字的由來

Fjotur（唸作「FYO-tur」）是古諾斯語的 *fjötur*，意思是枷鎖。在北歐神話裡，眾神用一條枷鎖綁住了巨狼芬里爾（Fenrir）：那就是 Gleipnir，矮人用六樣不存在的東西做成的緞帶，其中包括貓的腳步聲和山的根。它細得像絲，卻沒有任何東西能扯斷它。許多本來從沒打算一起工作的機器，綁成一台。

## 搭配 brunna

Fjotur 自己就能運作。它也是 [brunna](https://github.com/imaknas/brunna) 的一個服務，brunna 是一個自架的平台，讓寫程式的代理在你設定的規則下工作；[brunna-service.yaml](brunna-service.yaml) 是 brunna 執行它的方式。
