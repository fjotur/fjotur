[English](README.md)

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/mark-animated-dark.svg">
  <img alt="" src="docs/images/mark-animated-light.svg" width="96" height="96">
</picture>

<h1>Fjotur</h1>

<h3>把你的裝置連起來，跑任何一台單獨都跑不動的模型。</h3>

[![Release](https://img.shields.io/github/v/release/fjotur/fjotur)](https://github.com/fjotur/fjotur/releases/latest)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

[安裝](#安裝) · [更新](#更新) · [快速開始](#快速開始) · [功能](#功能) · [模型](#模型) ·
[運作方式](#運作方式) · [限制](#現況與已知限制) · [文件](#文件) · [參與貢獻](CONTRIBUTING.zh-TW.md)

</div>

---

Fjotur 把你手邊已經有的機器，例如一台 Mac 和一台裝了 NVIDIA 顯示卡的 Windows 電腦，合成一台 AI 機器，背後只有一個相容 OpenAI 的端點，讓它們一起跑同一個模型，每台只要借出用不到的記憶體。[已經比對過的模型](#同樣的文字實測過)，不管是哪台裝置在算，同一個請求都會寫出同樣的文字；如果有一台在回答到一半時被關掉，而另一台還有空間接下它那一段，回答會在停頓一下之後接著寫下去，文字也一樣。

## 安裝

一台電腦就能開始用：Apple 晶片的 Mac、Windows 電腦或 Linux 機器都可以（見[能在哪些機器上跑](#能在哪些機器上跑速度多少)）。想跑更大的模型或更長的上下文，就在同一個網路（同一個 Wi-Fi 或網路線）上多接幾台。在 Mac 上，macOS 會問一次要不要讓 Fjotur 尋找區域網路上的裝置，請允許。從家裡以外使用池子仍然需要一個免費的 Tailscale 帳號，每台機器都用同一個帳號登入，並且用 `fjotur pool create --network tailnet`。

在每一台 Mac 或 Linux 機器上（終端機）：

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

Linux 上如果說找不到 `curl`（剛裝好的 Ubuntu 桌面版就沒有），先執行 `sudo apt install curl`（只有這一步要輸入管理員密碼），再貼一次上面那行。

在每一台 Windows 電腦上（PowerShell）：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

安裝程式不需要管理員權限。它會下載固定版本的 `uv`（Python 的安裝工具）並檢查它的 SHA-256，接著裝好固定版本的 Python、Fjotur 以及這台機器的引擎需要的東西，最後讓 Fjotur 持續執行，並在瀏覽器裡打開它的本機網頁（透過 ssh 安裝時，則改成印出網頁的位址）。一步一步的說明，以及卡住時怎麼辦，在 [docs/install-guide.zh-TW.md](docs/install-guide.zh-TW.md)。

之後要打 `fjotur` 指令時，請開一個新的終端機（或 PowerShell）視窗：安裝用的那一個可能找不到這個指令。

## 更新

池子裡的每一台機器都要更新，要在每一台上各做一次。

在 Mac 或 Linux 上（終端機）：

```bash
fjotur upgrade
```

在 Windows 上，請重跑一次安裝指令（PowerShell）。從 1.10.1 或更早的版本更新時，之後要把電腦重新啟動並登入；在那之前，正在執行的 Fjotur 還是舊版（[原因](#現況與已知限制)）。

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

### 從機器上移除

`fjotur uninstall` 會讓 Fjotur 在這台機器上停止執行。`fjotur uninstall --purge` 還會移除它放進來的其他所有東西：它的設定（在建立池子的那台機器上，也包括池子的金鑰）、下載的模型、安裝的程式、`fjotur` 指令，以及 Mac 上的 Fjotur.app。它會列出每一項和它的大小，先問過你。`uv` 保留的 Python 與下載快取不會刪，因為其他程式可能也在用：`uv cache clean` 可以清空快取。

## 快速開始

在最常開著的那台機器上建立池子：在安裝程式打開的網頁上，選一個模型和要留多少記憶體給自己用，或在終端機執行下面的指令。第一次會下載一個模型（建立池子時這台借得出 7 GiB 以上，預設是 Qwen3.5 4B，大約 5 GB；不到 7 GiB 則是 Qwen2.5 1.5B，大約 2 GB）：

```bash
fjotur pool create
```

在 Windows 上，第一次執行 `fjotur pool create` 或 `fjotur join` 時，會先為處理器建置引擎，大約有兩三分鐘不會印出任何字，請等它跑完。

要用 Qwen4-35B-A3B 這個較大的專家混合模型，就改成指定它。它會下載一次大約 30 GB，一共需要借出大約 20 GiB。一台借得夠多，自己就跑得動；也可以例如用一台 Mac 借出 11 GiB，加上一台有 12 GB NVIDIA 顯示卡的電腦一起跑。放不下的話，本機網頁會說還需要多少記憶體，而在 *本機設定* 可以讓一台機器借出更多。第一次啟動會先花幾分鐘量測每台裝置，之後才開始回答。

```bash
fjotur pool create --model Qwen/Qwen4-35B-A3B
```

從第一台機器邀請其他每一台。它會印出一個邀請，是一行以 `fj1.` 開頭的文字；在另一台機器上執行 `fjotur join`，被問到時貼上它：

```bash
fjotur invite macbook
```

```bash
fjotur join
```

在驅動者上，也就是建立池子的那台機器，問它一個問題：可以用本機網頁的「對話」頁（`fjotur open`），也可以從在那台上執行的程式問。`fjotur endpoint` 會印出位址、池子提供的模型和金鑰放在哪裡;`<model>` 填其中一個名稱，例如 `Qwen/Qwen3.5-4B`。在 Mac 或 Linux 的終端機裡：

```bash
curl http://127.0.0.1:<port>/v1/chat/completions \
  -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "<model>", "messages": [{"role": "user", "content": "Hello"}],
       "temperature": 0.8, "seed": 7}'
```

在 Windows 的 PowerShell 裡：

```powershell
$body = @{ model = "<model>"; messages = @(@{ role = "user"; content = "Hello" }); temperature = 0.8; seed = 7 } | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod "http://127.0.0.1:<port>/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Headers @{ Authorization = "Bearer <key>" } -Body $body
$answer.choices[0].message.content
```

為 Ollama 做、能自己填金鑰的工具，例如 Open WebUI，用同一個位址但不加 `/v1`；它在這裡有哪些做不到，寫在 [docs/web-api.zh-TW.md](docs/web-api.zh-TW.md)。

要讓寫程式的工具使用池子，在驅動者上執行下面的指令；OpenCode 和 Codex 就把 `claude-code` 換成 `opencode` 或 `codex`。工具也要在那台上開，因為端點只在那台上回應：

```bash
fjotur connect claude-code --write --check
```

Claude Code 需要模型的上下文長度至少有 8,192 個 token。Qwen3.5 4B、Qwen2.5 0.5B 和 1.5B 一開始只有 2,048，請先在「模型」頁把長度選成 8K（Qwen3.5 4B 還可以更長，最多 128K）。Qwen2.5 14B 和 32B 最長只有 2,048，不能接寫程式的工具。Qwen4-35B-A3B 和其他較大的模型一開始就是 8,192。各個工具需要什麼，寫在 [docs/coding-tools.zh-TW.md](docs/coding-tools.zh-TW.md)。

| 指令 | 做什麼 |
| --- | --- |
| `fjotur open` | 打開本機網頁 |
| `fjotur status` | 這台機器現在在做什麼 |
| `fjotur endpoint` | 端點的位址、它提供的模型，以及金鑰放在哪裡（在驅動者上用） |
| `fjotur connect <工具> --write` | 讓 Claude Code（`claude-code`）、OpenCode（`opencode`）或 Codex CLI（`codex`）改用這個池子：[docs/coding-tools.zh-TW.md](docs/coding-tools.zh-TW.md) |
| `fjotur pause` / `fjotur resume` | 停止借出這台機器 / 再借出它 |
| `fjotur leave` | 這台機器離開池子 |
| `fjotur logs` | 這台機器最近的紀錄 |
| `fjotur upgrade` | 安裝最新版本，和安裝程式一樣，會用它擁有者的簽章檢查過。在 Windows 上請改成重跑一次安裝指令，見[更新](#更新) |
| `fjotur run --memory <GiB> [--each 'data/*'] -- <指令>` | 把這個資料夾和一個指令交給池子當指令工作，`--each` 對到的每個檔案各一個；`--memory` 是一份最多要多少記憶體，交出去之前先列出計畫。指令工作要先[打開](docs/job-contract.zh-TW.md#打開指令工作) |
| `fjotur wait` / `fjotur get` / `fjotur cancel` `<batch>` | 追蹤一批指令工作 / 把做完的拿回 `./fjotur-out/` / 停掉它 |
| `fjotur jobs status` | 這台機器上正在跑與排隊中的指令工作 |

## 功能

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="本機網頁：載入了 Qwen4-35B-A3B，它的 40 層分在一台 Mac mini 和一台電腦的 NVIDIA 顯示卡上；一批工作正在跑，電腦的主人在用電腦時，Mac mini 就自己接著做" src="docs/images/overview.png" width="800">
</picture>
</p>

- **把你的機器合成一個池子**。Apple 晶片的 Mac、有 NVIDIA 顯示卡的 Windows 電腦，以及它們的處理器，都加入同一個池子。模型按層切開，分給有空間的裝置，本機網頁會顯示每一層在哪裡跑。
- **一個端點，應用程式慣用的格式都能接**。支援 OpenAI 的 chat completions 與 Responses、Anthropic 的 Messages，也支援 Ollama 的格式，只要工具能自己填金鑰，例如 Open WebUI。另外附了一個給代理用的 MCP 伺服器（[docs/mcp.zh-TW.md](docs/mcp.zh-TW.md)）。
- **寫程式的工具也能用你自己的機器**。`fjotur connect` 會幫你設定好 Claude Code、OpenCode 或 Codex CLI，改用池子裡的模型，不用雲端業者的（[docs/coding-tools.zh-TW.md](docs/coding-tools.zh-TW.md)）。Claude Code 需要模型的上下文長度至少有 8,192 個 token。剛裝好的池子常常[記不住對話](docs/host.zh-TW.md#記住對話)，這時每一輪都會把整段對話重讀一次。
- **在網頁上換模型**。在「模型」頁下載一個模型，再按「執行」就能換它來服務；池子正在工作，或模型放不下時，會拒絕而不更動。之前選過長度的話，請先看[已知限制](#現況與已知限制)。
- **整批工作一次交出去**。在本機網頁上，用一句指示處理很多份文件，或一張表的每一列；也可以用 OpenAI 的批次 API（[docs/web-api.zh-TW.md](docs/web-api.zh-TW.md)）。你自己的程式也能分給池子跑，要先[打開指令工作](docs/job-contract.zh-TW.md#打開指令工作)：`fjotur run` 會交出一個資料夾和一個指令，每個檔案各跑一份。
- **每一種裝置都寫出同樣的文字**。Fjotur 自己的引擎用整數計算，所以同一個請求（同樣的 temperature 與 seed）不管由哪些裝置來跑，寫出的文字都一樣。哪些模型在哪些裝置上比對過，見[下面的表](#同樣的文字實測過)。另一台機器可以把一個回答重算一遍，逐字比對。
- **整數權重，和原始模型比過**。每個開放權重的模型都會一次轉成整數，再拿同樣的問題和原始模型比對結果：[有多接近](#跟原始模型有多接近)。
- **你的機器，你的網路**。在同一個 Wi-Fi 或網路線上的機器會直接互連：不用另外裝任何東西，不用在我們這裡開帳號，中間也沒有我們的伺服器。想從外面使用池子時，機器改成透過你自己的 [Tailscale](https://tailscale.com) 網路加入，這時流量可能經過它的中繼伺服器，但仍然是加密的，中繼看不到內容。
- **你的機器優先**。有東西佔滿螢幕，或筆電在用電池時，機器會讓出，等空下來再回來。

## 能在哪些機器上跑、速度多少

| 機器 | |
| --- | --- |
| Apple 晶片的 Mac | 支援 |
| 有 NVIDIA 顯示卡的 Windows | 支援：顯示卡與旁邊的處理器都能用 |
| 沒有 NVIDIA 顯示卡的 Windows | 用處理器跑。每次發版都會在一台沒有顯示卡的乾淨 Windows 上安裝，用最小的模型建立池子、回答一個問題 |
| 有 NVIDIA 顯示卡的 Linux | 支援：顯示卡與旁邊的處理器都能用。在 x86_64 的 Ubuntu 24.04 加 Tesla T4 上試過，接進一個由 Windows 主控的池子 |
| 沒有顯示卡的 Linux，或 Arm 的 Linux | 用處理器跑。每次發版都會在兩台沒有顯示卡的乾淨 Ubuntu 24.04 上安裝，x86_64 與 Arm 各一台，各自用最小的模型建立池子、回答一個問題 |
| AMD 或 Intel 的顯示卡 | 還不行 |

2026-12-21 用 1.10 版量的：這個版本附的 Qwen4-35B-A3B 3-bit 檔案，一次一個請求，每次都是新的文字，開著思考，所以出現第一個思考的 token 時，就算讀完提示。量的時候沒有別人在用這個池子，每次量之前 Mac mini 的平均負載在 0.5 到 8.2 之間。每一格先寫讀完新提示的時間，再寫回答寫得多快(取那次回答裡每兩段之間時間的中位數)。約 1K、8K 和下面更短的提示取三次的中位數，不算第一個請求，因為那次也包含載入模型;更長的各量一次。

| 機器(各放幾層) | 約 1K | 約 8K | 約 32K | 約 64K | 約 128K |
| --- | --- | --- | --- | --- | --- |
| 一台 Mac mini（M4 Pro）借出 11 GiB 給處理器，加上一張裝在 Windows PC 上的 RTX 4070 Ti 12 GB(22 + 18;32K 那次 21 + 19) | 1,081 個 token 4.5 秒;每秒 32 個 | 8,003 個 26.0 秒;每秒 27 個 | 31,901 個 99.3 秒;每秒 22 個 | 放不下 | 放不下 |
| 一台 Mac mini 借出 18 GiB 給處理器，加上那張 RTX 4070 Ti(35 + 5;128K 那次 33 + 7) | | | | 64,464 個 334 秒;每秒 26 個 | 127,925 個 667 秒;每秒 21 個 |
| 一台 Windows PC:它的處理器借出 16 GiB,加上它的 RTX 4070 Ti(21 + 19) | 1,081 個 6.5 秒;每秒 14 個 | 8,003 個 44.2 秒;每秒 13 個 | 31,901 個 184 秒;每秒 10 個 | | |
| 只用 Mac mini 的處理器，借出 30 GiB(40) | | | | 64,464 個 392 秒;每秒 38 個 | 127,925 個 808 秒;每秒 34 個 |

這些池子是只照寫的速度分層的；池子裡的裝置沒有都量過讀的速度時就會這樣。都量過的池子，層可能分得不一樣，讀長提示的速度也會不同。

更短的提示：第一種組合 569 個 token 3.2 秒、1,952 個 7.0 秒;只用一台 PC 的組合分別是 4.3 秒和 10.9 秒。

用 1.10.1 時，這台 PC 自己也答完了更長的提示：64,456 個 token 的，第一個字在 436 秒；127,916 個的在 1,194 秒。

慢的是讀很長的新提示。池子還記得一段對話時，下一輪只讀新加的部分：在那台 PC 上，記得住時第二輪的第一個字 0.6 秒就出來，整段重讀則要 23 秒。池子最多記住四段對話，放完模型後記憶體還放得下幾段就記幾段，**剛裝好時常常一段都放不下**。「模型」頁的上下文長度旁邊會寫記住幾段。怎麼讓它至少記住一段、代價是什麼，寫在 [docs/host.zh-TW.md](docs/host.zh-TW.md#記住對話)。

每寫一個 token，兩台之間只傳一小份計算結果，從不傳權重。只用一台 PC 的組合比較慢，是因為顯示卡放不下的層改由 PC 的處理器算，而它算這些比 Mac 慢。

## 模型

| 模型 | 種類 | 分在多台機器上 | 每一種裝置都寫出同樣的文字 |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 專家混合，40 層 | 可以：Mac mini 的處理器 28 層加 RTX 4070 Ti 12 層跑過；這樣寫出的文字和單一機器的是否相同還沒檢查 | 還沒檢查 |
| Qwen4-35B-A3B | 專家混合，40 層 | 可以 | 是，在[下面表格](#同樣的文字實測過)的三種裝置上 |
| Qwen4-35B-A3B-4bit（同一個模型，從 4-bit 檔做的：更接近原始模型，也比較大） | 專家混合，40 層 | 在一台借出 26 GiB 的 Mac mini 上跑過；分到兩台機器還沒量 | 還沒檢查 |
| Ornith-1.5-35B-A3B（ornith-ai 的模型；權重和 Qwen3.6-35B-A3B 最接近） | 專家混合，40 層 | 可以：Mac mini 的處理器 35 層加 RTX 4070 Ti 5 層跑過；這樣寫出的文字和單一機器的是否相同還沒檢查 | 還沒檢查 |
| Qwen3.8-27B | 線性與完整注意力，64 層 | 可以：Mac mini 的處理器 45 層加 RTX 4070 Ti 19 層跑過；這樣寫出的文字和單一機器的是否相同還沒檢查 | 還沒檢查 |
| Qwen3.5 4B（借出 7 GiB 以上時的預設） | 線性與完整注意力，32 層 | 在同一台機器的兩個單位上可以（7 層與 25 層），文字相同；分到兩台機器還沒檢查 | 是，在 M4 Pro 處理器與 NVIDIA T4 上 |
| Qwen2.5 0.5B Instruct | 密集，24 層 | 可以 | 是 |
| Qwen2.5 1.5B Instruct（借出不到 7 GiB 時的預設） | 密集，28 層 | 可以 | 是 |
| Qwen2.5 14B Instruct | 密集，48 層 | 可以 | 是 |
| Qwen2.5 32B Instruct | 密集，64 層 | 還不行（只用一台機器的處理器） | 還沒檢查 |

這些是這個版本支援的模型；每一個都固定在原始模型的某個版本，以及它整數檔案的雜湊。

## 同樣的文字，實測過

同一個模型、同一個請求，這些裝置算出的分數、寫出的文字、文字的分數與存下的狀態，雜湊都完全相同（— 表示沒有記錄）：

| 模型 | Apple M4 Pro，處理器 | x86 處理器（Windows） | NVIDIA RTX 4070 Ti | Apple GPU（Metal） |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 還沒檢查 | 還沒檢查 | 還沒檢查 | — |
| Qwen4-35B-A3B | 相同 | 相同 | 相同（第 2 到 39 層在顯示卡上，分成四段；其餘在 x86 處理器上） | 還不支援 |
| Ornith-1.5-35B-A3B | 還沒檢查 | 還沒檢查 | 還沒檢查 | — |
| Qwen3.8-27B | 還沒檢查 | 還沒檢查 | 還沒檢查 | — |
| Qwen3.5 4B | 相同 | — | — | — |
| Qwen2.5 0.5B | 相同 | 相同 | 相同 | 相同 |
| Qwen2.5 1.5B | 相同 | 相同 | 相同 | — |
| Qwen2.5 14B | 相同 | 相同 | 相同（24 層在顯示卡上） | — |

整數模型一步一步怎麼定義，寫在 [reference/integer_spec.py](reference/integer_spec.py)；每個引擎核心都和它逐位元比對過。Qwen3.5 4B 也在租來的 NVIDIA T4 上跑過：顯示卡算出的分數和定義逐位元相同，經過前台寫出的文字也和 M4 Pro 處理器每一輪都相同。Qwen3.8-27B 還沒有在不同裝置之間比過：目前只記錄到它在 M4 Pro 處理器上讀完一段短文字後的分數和定義逐位元相同。

## 跟原始模型有多接近

Fjotur 會把模型的權重一次轉成整數：Qwen2.5 與 Qwen3.5 4B 用 8-bit；Qwen3.8-27B 照它所根據的社群 4-bit 檔原本的位元數；Qwen4-35B-A3B 為了放得進家裡的機器，專家多半用 3 bits（少數用 4 或 5），大字表用 4，其餘用 6 到 8。這樣做出來的模型接近原始模型，但不是同一個。和原始模型用 32-bit 浮點計算相比：

| 模型 | 選擇題答對：原始 → 整數 | 和原始模型答案相同 |
| --- | --- | --- |
| Qwen2.5 0.5B | 600 題中 235 → 227 | 600 題中 551 |
| Qwen2.5 1.5B | 300 題中 165 → 159 | 300 題中 277 |

這些題目只看回答的第一個字母，也不給範例，所以數字不能拿來和公開發表的分數比；題目有 300 題時，差距在大約 5 分以內都只是雜訊。用模型自己的對話格式讀八段對話，模型打分最高的下一個詞，在 1,624 個位置中，0.5B 有 94.3% 和原始模型相同，1.5B 是 93.5%。Qwen3.5 4B 從原始模型自己的檔案轉成整數，用同樣的方法和原始權重以 64-bit 浮點計算的結果比，1,718 個位置中有 97.1% 相同，回答裡的 1,332 個位置是 97.4%；它的選擇題還沒問過。14B 與 32B 的檔案還要重做，重做好之前先不列它們的數字。

Qwen3.8-27B 用同樣的方法和原始權重比，八段對話的 2,050 個位置中有 92.0% 相同，回答裡的 1,332 個位置是 95.6%。它所根據的社群 4-bit 檔，照浮點算本身就是 93.7% 與 96.1%；和那份檔案比，整數模型在回答的位置有 98.7% 相同。已知的一個限制：248,320 個 token 裡有 54 個讀起來和原始模型不同，另外約 900 個略有不同（都是網頁樣板文字和少見詞的片段，一般的文章與程式很少出現），文字裡有這些 token 時，回答可能和原始模型不一樣。

Qwen4-35B-A3B 用同樣的方法和原始權重比，八段對話的 1,802 個位置中有 86.7% 相同，回答裡的 1,316 個位置是 89.5%。它所根據的社群 3 位元檔，照浮點算本身就是 86.8% 與 89.4%,所以差距幾乎都來自 3 位元檔;和那份檔案比，整數模型在回答的位置有 94.4% 相同。和同一份 4-bit 權重用浮點計算相比，整數在 300 題中答對 222 題，浮點是 218 題，在 50 個可檢查的任務中兩者都是 44 個，所以量不出有損失；現在附的 3-bit 檔案和那份 4-bit 檔案不相上下（243 與 240；43 與 44）。清單上也有它的 4 位元檔 Qwen4-35B-A3B-4bit（35.5 GiB，3 位元檔是 28.3 GiB）：從社群的 4 位元檔做成，1,802 個位置中有 89.5% 相同，回答裡的 1,316 個位置是 92.5%（3 位元檔是 89.5%）；在一台 Mac mini 上要借 26 GiB，3 位元檔是 20 GiB。長回答在任何模型上都還沒量過。

Qwen3.6-35B-A3B 從社群的 4-bit 檔做成，用同樣的方法和原始權重比，八段對話的 1,718 個位置中有 95.9% 相同，回答裡的 1,332 個位置是 96.1%。Ornith-1.5-35B-A3B 從它的發布者自己的 4-bit 檔做成，是 89.2% 和 92.6%;那份 4-bit 檔照浮點算本身就是 88.7% 和 91.7%,所以差距來自那份檔，不是整數。兩個模型在 M4 Pro 處理器上讀一段短文字之後的分數，都和定義逐位元相同。

## 運作方式

有一台機器是驅動者，負責接請求，並決定模型的每一部分在哪裡跑。模型被切成一段一段的層；每台有空間的裝置拿一段，請求按順序流過它們，一次一個 token。其他裝置透過你家裡的網路或 tailnet，主動連到驅動者上的交會點，所以只有驅動者需要讓別人連得到。在 Windows 上，第一次 `fjotur pool create` 會請管理員核准一次，讓同一個網路上的機器能連到它。每台裝置上的引擎都用整數計算，照著同一份寫好的規格，這就是為什麼 Apple GPU、NVIDIA 顯示卡和處理器會寫出同樣的文字，也能互相檢查。

有裝置在回答到一半時離開，它那幾層會載入到還有空間的地方，然後回答接著寫。小模型只要幾秒；35B 的專家混合模型大約一分鐘，這是用它較早的 4-bit 檔案量的。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pool-dark.svg">
  <img alt="你的應用程式只跟一個端點講話；48 層模型的第 1 到 24 層在一台 Mac mini 的 GPU 上跑，第 25 到 48 層在一台電腦的 NVIDIA 顯示卡上跑，透過你自己的網路連在一起" src="docs/images/pool-light.svg" width="800">
</picture>

## 現況與已知限制

還沒有：其他模型家族，以及你不認識的人的機器。

- **模型**：只有表格裡的[模型](#模型)，到目前都來自同一個家族。Qwen4-35B-A3B：12 GB 的顯示卡放不下整個模型，所以顯示卡那一欄是一次一部分檢查的；在 Mac 上它在處理器上跑，因為 Mac 的 GPU 核心不會算它那幾種層。
- **長時間思考**：Qwen4-35B-A3B 會先思考再回答，而提示、思考和回答共用池子服務的上下文長度（8K 到 128K，在網頁上選）。日常的問題 8K 就放得下；在 8K 時，有一題困難的計數問題把位置全用在思考上，最後沒有給出答案。回覆碰到這個上限時，聊天畫面會說明；在那裡把「思考」關掉，位置就會留給回答。
- **這個版本的已知問題**寫在[更新紀錄](CHANGELOG.zh-TW.md)裡它的版本底下，也寫了在修好之前可以怎麼做。
- **在 Windows 上升級（1.5.0 到 1.10.1）**：`fjotur upgrade` 可能會失敗，顯示 `[WinError 32]`，原本的版本不變。請改成重跑一次[安裝指令](#安裝)，再把電腦重新啟動並登入；在那之前，正在執行的 Fjotur 還是舊版。
- **選過長度之後再換模型（1.10.0 與 1.10.1）**：在「模型」頁選過上下文長度的話，再到那裡換成別的模型，池子可能最多 30 分鐘什麼都服務不了。換之前要先做什麼，寫在[更新紀錄](CHANGELOG.zh-TW.md)的 1.10.1 底下。
- **接近原始模型，但不相同**。整數模型和它所來自的浮點模型有一點差異，所以同樣的提示，它不一定會選和原始模型一樣的 token（[量過](#跟原始模型有多接近)）。
- **「每台裝置都寫出同樣的文字」只在 Fjotur 的整數引擎之間成立**，不包括 MLX 或 PyTorch 這類浮點引擎，雖然池子也能用它們。
- **取樣**：temperature、seed、`top_k`、`top_p`、`presence_penalty` 與 `frequency_penalty`。Fjotur 版本比驅動者舊的裝置，會拒絕用到後面四個的請求。
- **速度**取決於你的機器和它們之間的連線。文件裡的數字是在少數幾台機器上量的，不是普遍的結果。
- **只用你自己的機器**。池子是給你擁有或信任的機器用的；借給陌生人或向陌生人借，不在這個儲存庫的範圍內。指令工作也一樣，只接受你自己專案的程式，也只在你自己的機器上執行；它們不是用來跑別人工作的管道。如果你加入的是別人建立的池子，它的主控看得到你在那個池子裡問的一切；如果你把機器借給指令工作（預設不借，要你自己打開），主控就能用你的帳號在上面執行程式。
- **系統**：在 Apple 晶片的 macOS、有 NVIDIA 顯示卡的 Windows、有 NVIDIA 顯示卡的 Ubuntu 24.04，以及沒有顯示卡的 Ubuntu 24.04（x86_64 與 Arm）上測試過。在 Linux 上，Fjotur 裝成你自己的背景服務，不用 `sudo`，重開機後會自己起來。
- **Linux 桌機**：沒有螢幕的 Linux 機器會一直出借。打字或移動游標時要不要讓出，由你決定：預設不會，要的話在本機網頁的「本機設定」打開「偵測到使用者操作時」。GNOME 和 X11 上的 KDE 看得出你在操作，Wayland 上的 KDE 還看不出來。Wayland 上也看不到全螢幕的視窗，所以會一直出借，直到你暫停它。在跑 GNOME 46 和 KDE Plasma 5.27 的虛擬機上試過，還沒在有人實際使用的 Linux 桌機上試過。
- **NVIDIA 驅動程式**：安裝程式會讀顯示卡的驅動程式支援哪個 CUDA（`nvidia-smi`，右上角）。13.2 以上會裝為 CUDA 13.2 建置的 PyTorch 2.15.0，已在實體顯示卡上檢查過；12.6 到 13.1 會裝為 CUDA 12.6 建置的 PyTorch 2.14.1，還沒在實體顯示卡上檢查；更舊的驅動程式會讓安裝停下，請你先更新驅動程式。
- **在家以外**：從家裡以外連到池子，目前需要 Tailscale。

## 會連到哪裡

不會有任何東西傳給我們：這個版本不收集任何使用統計。除了你自己的機器，它只會連到這些服務：

- **安裝時**：GitHub（版本檔案，以及固定版本的 `uv` 和 Python）、PyPI（Python 套件）、`download.pytorch.org`（PyTorch，只在有 NVIDIA 顯示卡的機器上）。
- **執行時**：Hugging Face，用來下載你選的模型；以及只有在你的池子用到時才會連的 Tailscale（它的協調伺服器會知道哪些機器是你的；它看不到機器之間傳了什麼）。指令工作也會到你指定的地方抓取你給它的輸入。

## 機器圖鑑

機器圖鑑是用來呈現哪些機器合在一起能跑哪個模型，以及跑多快。在本機網頁上，*產生機器圖鑑報告* 會跑一次標準測試（大約一分鐘，池子要正在提供 Qwen2.5 1.5B 或 14B），並顯示它要分享的報告：每台裝置的種類、型號與記憶體、系統的主版本、速度和答案的雜湊；絕不包含機器名稱、位址、金鑰或你問過的任何東西。在這個版本裡，報告只留在你這裡：你可以複製它，沒有任何東西會把它送出去。等圖鑑的條款寫清楚收集什麼、誰保管、拿來做什麼、以及怎麼要求移除一筆資料之後，才會開放傳送。

## 文件

每份文件都有繁體中文版和英文版（英文版在 `docs/<name>.md`）。

| | |
| --- | --- |
| [docs/install-guide.zh-TW.md](docs/install-guide.zh-TW.md) | 一步一步安裝，以及卡住時怎麼辦 |
| [docs/ai-setup.zh-TW.md](docs/ai-setup.zh-TW.md) | 給幫別人設定 Fjotur 的 AI 助理：要執行什麼、要問什麼、怎麼確認成功了 |
| [docs/architecture.zh-TW.md](docs/architecture.zh-TW.md) | 池子是怎麼組成的：單元、配置、什麼在哪裡決定 |
| [docs/wire.zh-TW.md](docs/wire.zh-TW.md) | 機器之間的協定，一個訊框一個訊框地說明 |
| [docs/cores.zh-TW.md](docs/cores.zh-TW.md) | 每一種處理器上的整數引擎 |
| [reference/](reference/) | 整數模型的規格與參考實作 |
| [docs/mcp.zh-TW.md](docs/mcp.zh-TW.md) | 給代理用的 MCP 工具 |
| [docs/coding-tools.zh-TW.md](docs/coding-tools.zh-TW.md) | 讓 Claude Code、OpenCode 或 Codex CLI 用池子當它們的模型：`fjotur connect` |
| [docs/host.zh-TW.md](docs/host.zh-TW.md) | 一台機器的設定檔（`host.toml`），以及池子怎麼記住對話 |
| [docs/web-api.zh-TW.md](docs/web-api.zh-TW.md) | 本機網頁與它背後的 API |
| [docs/privacy.zh-TW.md](docs/privacy.zh-TW.md) | 什麼會留在你的機器上，以及別的成員的機器能看到什麼 |
| [docs/job-contract.zh-TW.md](docs/job-contract.zh-TW.md) | 指令工作：交出去的是什麼樣子，拿回來的是什麼 |
| [CHANGELOG.zh-TW.md](CHANGELOG.zh-TW.md) | 每一版改了什麼 |
| [docs/releases.zh-TW.md](docs/releases.zh-TW.md) | 版號怎麼定，以及發版時怎麼檢查、簽章 |

## 貢獻與安全

歡迎在同樣的授權下貢獻；每個 commit 都用 `git commit -s` 簽署。請看 [CONTRIBUTING.zh-TW.md](CONTRIBUTING.zh-TW.md)。問題與想法請發在這個儲存庫的 issues。要回報安全問題，請在這個儲存庫使用 GitHub 的私下漏洞回報，不要開公開的 issue；[SECURITY.zh-TW.md](SECURITY.zh-TW.md) 說明要附上什麼，以及哪些算數。

## 授權

這個儲存庫裡的程式碼與文件採用 [Apache License 2.0](LICENSE) 授權：引擎、在你自己的機器上跑一個模型的池子、本機網頁、API 與 MCP 端點，以及你可以自己架的交會點。Fjotur 的名稱與標誌不在授權範圍內；請看 [NOTICE](NOTICE)。

我們承諾的：

- **引擎與個人池子會一直是 Apache 2.0**。我們不會把這個儲存庫的程式碼改成更嚴格的授權。這也是為什麼我們只請貢獻者做 [DCO 簽署](CONTRIBUTING.zh-TW.md)，而不要求 CLA。
- **把你自己的機器合成池子會一直免費**。這個版本為你擁有的機器做的事（池子、本機網頁、相容 OpenAI 的端點、MCP 伺服器），不會從免費版拿掉再賣回給你。
- **你的機器，不用帳號**。把你自己的電腦合成池子，不需要在我們這裡開帳號，也不需要我們的伺服器。不會有任何東西自動傳給我們；要不要分享你裝置的任何資訊，由你在看過內容之後自己決定。

另外分開的：

- **商業使用**程式碼，在 Apache 2.0 的條款下是允許的。授權涵蓋的是程式碼；它不給予名稱或標誌的任何權利，也不給予任何人的機器或我們經營的任何服務的權利。
- **名稱與標誌**。「Fjotur」與它的標誌代表這個專案，不隨程式碼授權。修改過的版本，或用這份程式碼做的產品或服務，需要有自己的名稱與標誌，也不能暗示它是官方的或經過我們認可。用文字直接說明它衍生自 Fjotur 是可以的。
- **付費服務**，如果哪天有的話（例如給團隊用的工具、在許多消費者機器上做裝置測試，或一個借出與借用閒置機器的網路），會是各自有條款的獨立產品。它們可能建立在這份程式碼上；把你自己的機器合成池子永遠不需要它們。

授權聲明請看 [NOTICE](NOTICE)。

## 名字的由來

Fjotur（唸作「FYO-tur」）是古諾斯語的 *fjötur*，意思是枷鎖。在北歐神話裡，眾神用一條枷鎖綁住了巨狼芬里爾（Fenrir）：那就是 Gleipnir，矮人用六樣不存在的東西做成的緞帶，其中包括貓的腳步聲和山的根。它細得像絲，卻沒有任何東西能扯斷它。許多本來從沒打算一起工作的機器，綁成一台。

## 搭配 brunna

Fjotur 是 [brunna](https://github.com/imaknas/brunna) 生態系裡的專案之一。brunna 是一個自架的平台，讓寫程式的代理在你設定的規則下自己工作。

Fjotur 自己就能運作；用它不需要 brunna。在 brunna 底下，它是一個服務：專案的代理呼叫它的 MCP 工具，去問池子裡的模型，或把指令工作交給池子；由擁有者決定哪些專案可以呼叫它，每一次呼叫都記在發出呼叫的那個專案名下。[brunna-service.yaml](brunna-service.yaml) 是 brunna 執行它的方式（它的 CLI 與 MCP 伺服器，在 brunna 的沙箱裡執行）。同一個生態系的其他專案包括 [The Crucible](https://github.com/imaknas/the-crucible)，它會把同一個問題同時問好幾個家族的模型。
