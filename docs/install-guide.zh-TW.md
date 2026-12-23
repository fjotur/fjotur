[English](install-guide.md)

# Fjotur:把你的幾台電腦合成一台

大約 15 分鐘。你需要:一台電腦就能開始(Apple 晶片的 Mac、Windows 電腦或 Linux 機器；Windows 和 Linux 上有 NVIDIA 顯示卡會比較快)。想跑更大的模型或更長的上下文,就在同一個網路(同一個 Wi-Fi 或網路線)上多接幾台。

不用註冊，也不用另外裝其他東西(Linux 上可能要先裝 `curl`，見第 1 步)。想在外面也連回家裡的池子，看最後的「用 Tailscale」。

## 1. 每一台都裝 Fjotur

**Mac**:打開「終端機」,貼上這行,按 Enter:

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

**Linux**:打開終端機，貼上同一行，按 Enter。如果說找不到 `curl`(剛裝好的 Ubuntu 桌面版就沒有),先打 `sudo apt install curl`(只有這一步要輸入管理員密碼),再貼一次那一行。

**Windows**:打開「PowerShell」,貼上這行,按 Enter。有 NVIDIA 顯示卡的話，驅動要夠新：在 PowerShell 打 `nvidia-smi`,右上角的「CUDA Version」要 12.6 以上。

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

它會自己裝好 Fjotur 與需要的東西(不需要管理員權限),讓 Fjotur 在背景一直開著，最後在瀏覽器打開這台的**本機網頁**。
之後要再打開網頁，開一個**新的**終端機視窗打 `fjotur open`(安裝用的那個可能找不到 `fjotur`)。透過 ssh 安裝時不會開瀏覽器，改成印出網頁的位址。

Mac 上會跳一則「背景活動」的通知，寫著 Fjotur,這是它在背景借出用的。之後在 Mac 上加入池子時，系統會問一次要不要讓 Fjotur 尋找區域網路上的裝置，按「允許」。

## 2. 第一台:建立你的池子

挑一台當「主機」(最好是最常開著的那台),在它的網頁上建立運算池:

- 選一個模型。每個模型旁邊會寫下載多大、這台放不放得下;放不下的寫「要再加機器」,還是可以選，等其他台加入就夠了。
- 「留給自己」是這台要留給你自己用的記憶體，網頁會寫出這樣能借出多少。不確定就用預設的。
- 按「建立」。如果這台是 Windows,第一次會跳出一個要系統管理員核准的視窗，按「是」。它只讓同一個網路裡的電腦連進來。
- 第一次會下載模型(這台借得出 7 GiB 以上，預設是 Qwen3.5 4B，約 5 GB；不到的話是 Qwen2.5 1.5B，約 2 GB),網頁會顯示進度，接著第一次啟動會先測速度，好了就跳到總覽。

## 3. 其他台:加入

在**第一台**的網頁上按「新增裝置」,替第二台取個名字，按「產生邀請碼」。它會給你一個邀請碼，是一行以 `fj1.` 開頭的文字，
複製起來。到**第二台**開一個**新的**終端機視窗(或新的 PowerShell;安裝時開著的那個找不到 `fjotur`),打 `fjotur join` 按 Enter，問的時候貼上邀請碼。
它會等到這台真的加入、開始幫忙算才說好;第一台的網頁也會寫「已加入」。邀請碼只能用一次，過了網頁上寫的時間就失效。

也可以都在終端機做：在第一台打 `fjotur invite macbook`(`macbook` 換成第二台的名字),在第二台打 `fjotur join`,問的時候貼上。

## 4. 問問題

在第一台的網頁上打開「對話」,打一個問題，按 Enter。有回答就表示全部都好了。

第一台網頁的「API 存取」頁上有「端點」和「API 金鑰」,旁邊有「複製」:在第一台上，任何支援 OpenAI 格式的 app 都可以接，網頁的「設定方式」寫了怎麼填。
在終端機打 `fjotur endpoint` 會印出位址，以及金鑰存在哪個檔案。

**接 coding 工具**:Claude Code、OpenCode 和 Codex CLI 都能把池子當成它們的模型。請先在「模型」頁把長度選成 8K 或更長：預設的模型一開始只有 2,048,而 Claude Code 少於 8K 就不能用。接著在第一台打 `fjotur connect claude-code --write --check`,另外兩個工具就把 `claude-code` 換成 `opencode` 或 `codex`;工具也要在第一台上開。剛裝好的池子常常記不住對話，每一輪都要等整段重讀一次;怎麼看、怎麼改，寫在 [coding-tools.zh-TW.md](coding-tools.zh-TW.md)。

裝好的機器預設**不會**因為你在打字或動滑鼠而停;有東西全螢幕(遊戲、影片)或筆電用電池時才會停下來,插上電、離開全螢幕就恢復。
想要「我在用就停」,之後可以在本機網頁的設定裡打開。

M4 的 Mac 如果沒裝 Xcode 命令列工具,整數引擎不會用到晶片的矩陣單元,讀很長的前文、同時算好幾個回答時會慢一些;
裝了工具(終端機打 `xcode-select --install`)就用得到。

## 常用的

| 指令 | 做什麼 |
| --- | --- |
| `fjotur open` | 打開這台的本機網頁 |
| `fjotur status` | 這台現在在做什麼 |
| `fjotur pause` / `fjotur resume` | 先不要借出 / 再借出 |
| `fjotur leave` | 這台離開池子 |
| `fjotur upgrade` | 更新到最新版，跟安裝時一樣先驗過簽章。在 Windows 上目前可能會失敗：請改成重貼一次安裝指令，再把電腦重新啟動並登入 |

## 卡住了

- **網頁說「Windows 防火牆要系統管理員同意，才會放行 Fjotur」**:第一台是 Windows,剛才那個系統管理員的視窗被關掉或按了「否」。在網頁按「重試」,這次按「是」。
- **Mac 加入時，終端機說「Fjotur 沒有區域網路的權限」**:「允許」的視窗被按掉了。到「系統設定 > 隱私權與安全性 > 區域網路」,把 Fjotur 打開。不用重打指令，打開後它會自己接著加入。
- **加入時說「連不到 …:那台可能沒開」**:第一台沒開，或兩台不在同一個網路。打開第一台、接到同一個網路就好，它會一直試。
- **加入時連不到第一台**:確認兩台接在同一個網路。有些路由器的「訪客網路」不讓電腦互相連線，換成一般的網路再試。
- **「this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer」**:顯示卡的驅動太舊了。用 NVIDIA App 或到 NVIDIA 官網更新驅動，再貼一次安裝指令。
- **Mac 上 `fjotur leave` 說連不到第一台**:可能是系統問「終端機」要不要找區域網路上的裝置時按了不允許。在第一台打 `fjotur pool remove <這台的名字>`,一樣能把它移出池子。
- **回答比想像中慢**:看「總覽」,上面有每個裝置放了哪幾層。顯示卡放不下的層會由處理器算，比較慢。AMD 和 Intel 的顯示卡目前還用不到。很長的新問題也要先讀完才會開始寫：在一台 PC 上，由 12 GB 的 NVIDIA 顯示卡和處理器一起跑 Qwen4-35B-A3B,讀約 8,000 個 token 花了 44 秒。
- **下載很久**:模型第一次要下載，網頁上看得到進度。
- **網頁一直停在「第一次啟動，正在測速度」,寫著這台暫時停下來了**:這台在讓給你自己用(全螢幕、用電池，或記憶體比「留給自己」的少)。原因消失後會自己接著測;是記憶體不夠的話，就在同一頁把「留給自己」調低。
- **網頁打不開**:Fjotur 可能還在啟動，等一分鐘再打 `fjotur open`;還是不行，`fjotur status` 會說它現在怎麼樣。
- 其他問題:把 `fjotur status` 印出來的貼給我們。

## 用 Tailscale

在外面也要連回家裡的池子，現在要用 Tailscale,之後會內建，不用另外裝。

做法:
1. 每一台都到 <https://tailscale.com/download> 下載安裝，打開它，用**同一個帳號**登入(Google、Apple、Microsoft 帳號都可以)。
2. 第一台的池子改在終端機建立：打 `fjotur pool create --network tailnet`(網頁上還不能選 Tailscale)。其他台加入照上面，網頁的「新增裝置」也會提醒新裝置要裝 Tailscale、用同一個帳號登入。

卡住的話:
- **「Tailscale is not logged in」**:打開 Tailscale,登入，跟其他台同一個帳號。
- **「Tailscale would not forward port 47311」**:打開 Tailscale 的管理頁，確認沒有關掉 Serve。把它說的那一行完整貼給我們。
