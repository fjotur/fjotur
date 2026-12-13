[English](install-guide.md)

# Fjotur:把你的幾台電腦合成一台

大約 15 分鐘。你需要:兩台以上的電腦(Apple 晶片的 Mac,或有 NVIDIA 顯示卡的 Windows),接在同一個網路上(同一個 Wi-Fi 或網路線)。

不用註冊，也不用另外裝其他東西。想在外面也連回家裡的池子，看最後的「用 Tailscale」。

## 1. 每一台都裝 Fjotur

**Mac**:打開「終端機」,貼上這行,按 Enter:

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

**Windows**:打開「PowerShell」,貼上這行,按 Enter。有 NVIDIA 顯示卡的話，驅動要夠新：在 PowerShell 打 `nvidia-smi`,右上角的「CUDA Version」要 12.6 以上。

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

它會自己裝好 Fjotur 與需要的東西(不需要管理員權限)。指令叫 `fjotur`。
最後一行會說這台可以借出什麼(例如「cpu: the processor, 16 GiB of its memory」)。

Mac 上會跳一則「背景活動」的通知，寫著 Fjotur,這是它在背景借出用的。之後在 Mac 上建池子或加入時，系統會問一次要不要讓 Fjotur 尋找區域網路上的裝置，按「允許」。

裝好之後,**開一個新的終端機視窗**(或新的 PowerShell),後面的指令才找得到 `fjotur`。

## 2. 第一台:建立你的池子

挑一台當「主機」(最好是最常開著的那台),在它上面打:

```bash
fjotur pool create
```

- 它會列出這台打算借出的記憶體,按 Enter 同意。
- 如果這台是 Windows,第一次會跳出一個要系統管理員核准的視窗，按「是」。它只讓同一個網路裡的電腦連進來。
- 第一次會下載模型(預設 Qwen2.5 1.5B,約 2 GB),會顯示進度。
- 好了之後它會印出一個網址和一把金鑰:這就是你的模型的入口,任何支援 OpenAI 格式的 app 都可以接。

## 3. 其他台:加入

在**第一台**上打(把 `macbook` 換成你想給第二台的名字):

```bash
fjotur invite macbook
```

它會印出一串 `fj1.` 開頭的邀請碼，複製起來。到**第二台**的終端機打 `fjotur join`,它問的時候貼上，按 Enter。
一樣會列出打算借出的,按 Enter 同意;它會等到這台真的加入、開始幫忙算才說好。

## 4. 問問題

在第一台打 `fjotur endpoint`,看入口的網址與金鑰在哪裡。

裝好的機器預設**不會**因為你在打字或動滑鼠而停;有東西全螢幕(遊戲、影片)或筆電用電池時才會停下來,插上電、離開全螢幕就恢復。
想要「我在用就停」,之後可以在本機網頁的設定裡打開。

M4 的 Mac 如果沒裝 Xcode 命令列工具,整數引擎不會用到晶片的矩陣單元,讀很長的前文、同時算好幾個回答時會慢一些;
裝了工具(終端機打 `xcode-select --install`)就用得到。

## 常用的

| 指令 | 做什麼 |
| --- | --- |
| `fjotur status` | 這台現在在做什麼 |
| `fjotur pause` / `fjotur resume` | 先不要借出 / 再借出 |
| `fjotur leave` | 這台離開池子 |
| `fjotur upgrade` | 更新到最新版，跟安裝時一樣先驗過簽章 |

## 卡住了

- **「Windows Firewall does not let the other machines on this network reach port 47311」**:第一台是 Windows,剛才那個系統管理員的視窗被關掉或按了「否」。再打一次 `fjotur pool create`,這次按「是」。
- **Mac 加入時，終端機說「Fjotur 沒有區域網路的權限」**:「允許」的視窗被按掉了。到「系統設定 > 隱私權與安全性 > 區域網路」,把 Fjotur 打開。不用重打指令，打開後它會自己接著加入。
- **加入時說「連不到 …:那台可能沒開」**:第一台沒開，或兩台不在同一個網路。打開第一台、接到同一個網路就好，它會一直試。
- **加入時連不到第一台**:確認兩台接在同一個網路。有些路由器的「訪客網路」不讓電腦互相連線，換成一般的網路再試。
- **「this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer」**:顯示卡的驅動太舊了。用 NVIDIA App 或到 NVIDIA 官網更新驅動，再貼一次安裝指令。
- **Mac 上 `fjotur leave` 說連不到第一台**:可能是系統問「終端機」要不要找區域網路上的裝置時按了不允許。在第一台打 `fjotur pool remove <這台的名字>`,一樣能把它移出池子。
- **下載很久**:模型第一次要下載;`fjotur status` 看得到進度。
- 其他問題:把 `fjotur status` 印出來的貼給我們。

## 用 Tailscale

在外面也要連回家裡的池子，現在要用 Tailscale,之後會內建，不用另外裝。

做法:
1. 每一台都到 <https://tailscale.com/download> 下載安裝，打開它，用**同一個帳號**登入(Google、Apple、Microsoft 帳號都可以)。
2. 第一台建池子時改打 `fjotur pool create --network tailnet`,其他照上面。

卡住的話:
- **「Tailscale is not logged in」**:打開 Tailscale,登入，跟其他台同一個帳號。
- **「Tailscale would not forward port 47311」**:打開 Tailscale 的管理頁，確認沒有關掉 Serve。把它說的那一行完整貼給我們。
