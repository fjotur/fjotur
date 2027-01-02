[English](install-guide.md)

# Fjotur:把你的幾台電腦合成一台

一台電腦就能開始(Apple 晶片的 Mac、Windows 電腦或 Linux 機器；Windows 和 Linux 上有 NVIDIA 顯示卡會比較快)。安裝大約 15 分鐘，下載模型的時間另外算。想跑更大的模型或更長的上下文(一次能讀進多少文字，用 token 算;1,000 個 token 大約是 750 個英文單字),就在同一個網路(同一個 Wi-Fi 或網路線)上多接幾台。

不用註冊，也不用另外裝其他東西(Linux 上可能要先裝 `curl`，見第 1 步)。想在外面也連回家裡的運算池，看最後的「用 Tailscale」。

## 1. 每一台都裝 Fjotur

**Mac**:打開「終端機」,貼上這行,按 Enter:

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

**Linux**:打開終端機，貼上同一行，按 Enter。如果說找不到 `curl`(剛裝好的 Ubuntu 桌面版就沒有),先打 `sudo apt install curl`(只有這一步要輸入管理員密碼),再貼一次那一行。

**Windows**：Windows 11 開著「智慧型應用程式控制」時，目前還不能用 Fjotur；在「開始」功能表搜尋這個名稱就看得到（[說明](when-it-fails.zh-TW.md#安裝)）。沒有開啟的話，打開「PowerShell」，貼上這行，按 Enter。有 NVIDIA 顯示卡的話，驅動要夠新：在 PowerShell 打 `nvidia-smi`,右上角的「CUDA Version」要 12.6 以上。

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

它會自己裝好 Fjotur 與需要的東西(不需要管理員權限),讓 Fjotur 在背景一直開著，最後在瀏覽器打開這台的**本機網頁**。
之後要再打開網頁，開一個**新的**終端機視窗打 `fjotur open`(安裝用的那個可能找不到 `fjotur`)。透過 ssh 安裝時不會開瀏覽器，改成印出網頁的位址。如果瀏覽器從沒這樣打開過網頁，只輸入位址是打不開的：請用 `fjotur open`、Fjotur 圖示，或 `fjotur open --no-browser` 印出的位址。

Mac 上可能會跳一則 Fjotur 的「背景活動」通知。這是正常的，這樣它才能在背景執行。之後在 Mac 上加入運算池時，系統會問一次要不要讓 Fjotur 尋找區域網路上的裝置，按「允許」。

## 2. 第一台:建立你的運算池

先挑**第一台**,之後問題都由它接。最好挑最常開著的那台，因為它關機或睡眠時，整個運算池都不能用，要等它回來。它不必是你平常工作的那台:coding 工具和你自己的程式，在運算池裡你自己的任何一台電腦上都能用。在它的網頁上建立運算池:

- 選一個模型。每個模型旁邊會寫下載多大、這台放不放得下。寫「記憶體還差」的，是現在空著的記憶體不夠：關掉一些程式，或按按鈕少留一點給自己，夠了才能按「建立」。寫「要再加機器」的，這台自己放不下，還是可以選，等其他台加入、借出的夠多就放得下(每台在自己網頁的「本機設定」調高借出的記憶體)。
- 「留給自己」是這台要留給你自己用的記憶體，網頁會寫出這樣能借出多少。不確定就用預設的。
- 按「建立」。如果這台是 Windows,第一次會跳出一個要系統管理員核准的視窗，按「是」。它只讓同一個網路裡的電腦連進來。
- 第一次會下載模型(這台借得出 8.1 GiB 以上，預設是 Qwen3.5 4B，約 5 GB；4.0 GiB 以上是 Qwen2.5 1.5B，約 2 GB；再少就是 Qwen2.5 0.5B，約 0.6 GB),網頁會顯示進度，接著第一次啟動會先測速度，好了就會打開「對話」。網頁上「能借出」寫的 GB，就是這裡的 GiB。

## 3. 其他台:加入

在**第一台**的網頁上按「新增裝置」,替第二台取個名字，按「產生邀請碼」。它會給你一個邀請碼，是一行以 `fj1.` 開頭的文字，
複製起來。到**第二台**開一個**新的**終端機視窗(或新的 PowerShell;安裝時開著的那個找不到 `fjotur`),打 `fjotur join` 按 Enter，問的時候貼上邀請碼。
它說加入了就完成了，第一台的網頁上也看得到。邀請碼只能用一次，過了網頁上寫的時間就失效。

也可以都在終端機做：在第一台打 `fjotur invite macbook`(`macbook` 換成第二台的名字),在第二台打 `fjotur join`,問的時候貼上。

## 4. 問問題

在第一台的網頁上打開「對話」,打一個問題，按 Enter。有回答就表示全部都好了。

運算池裡你自己的每一台電腦，網頁的「API 存取」頁上都有那台的「端點」和「API 金鑰」,旁邊有「複製」:在那台上，任何支援 OpenAI 格式的 app 都可以接，同一頁的「設定方式」寫了怎麼填。每台的金鑰不同，要用那台自己的。用 API 交批次只能在第一台。1.12 之前加入的電腦，API 一開始是關的：兩台都更新到 1.12 後，到第一台的「API 存取」頁打開。在終端機用 `fjotur invite` 邀請時，選了是別人的電腦，就沒有 API，目前也還不會分到模型的運算。
在終端機打 `fjotur endpoint` 會印出位址，以及金鑰存在哪個檔案。

從 Windows 的 PowerShell 問一題（`<port>`、`<key>`、`<model>` 換成上面看到的）：

```powershell
$body = @{ model = "<model>"; messages = @(@{ role = "user"; content = "Hello" }); temperature = 0.8; seed = 7 } | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod "http://127.0.0.1:<port>/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Headers @{ Authorization = "Bearer <key>" } -Body $body
$answer.choices[0].message.content
```

**接 coding 工具**:Claude Code、OpenCode 和 Codex CLI 都能把運算池當成它們的模型。

1. 在「模型」頁看現在用的是哪個模型。寫程式建議用 Qwen4-35B-A3B：在 1.10.1 上，7 件專案修改改對 6 件（每件只做一次，用 64K 的上下文長度，運算池也記得住對話）；Qwen2.5 0.5B 和 1.5B 接得上，但太小，寫不出程式。大的工作請拆成小步驟，它寫好後，請自己執行一次再採用。新的運算池一開始是 8K,只夠確認接得上，不夠真的改專案;放得下的話，請在同一頁選 64K。1.11.0 之前建立的運算池可能比 8K 短，那樣 Claude Code 不能用。
2. 在你寫程式的那台執行 `fjotur connect claude-code --write --check`;OpenCode 和 Codex 就把 `claude-code` 換成 `opencode` 或 `codex`。
3. 在那台上照平常的方式打開工具。

如果每一輪都很慢，到「模型」頁看上下文長度旁邊的字：寫「每輪重讀」就是運算池記不住對話，每次都要整段重讀，剛裝好時常常是這樣。要改得編輯第一台的設定檔：[做法在這裡](host.zh-TW.md#記住對話)。

裝好的機器預設**不會**因為你在打字或動滑鼠而停;有東西全螢幕，或筆電用電池時才會停下來；離開全螢幕就恢復。
想要「我在用就停」,之後可以在本機網頁的設定裡打開。

## 常用的

| 指令 | 做什麼 |
| --- | --- |
| `fjotur open` | 打開本機網頁 |
| `fjotur status` | 這台機器現在在做什麼 |
| `fjotur endpoint` | 端點在這台機器上的位址、它提供的模型，以及金鑰放在哪裡 |
| `fjotur connect <工具> --write` | 讓 Claude Code（`claude-code`）、OpenCode（`opencode`）或 Codex CLI（`codex`）改用這個運算池：[docs/coding-tools.zh-TW.md](coding-tools.zh-TW.md) |
| `fjotur pause` / `fjotur resume` | 停止借出這台機器 / 再借出它 |
| `fjotur leave` | 這台機器離開運算池，Fjotur 和模型都留著 |
| `fjotur logs` | 這台機器最近的紀錄。最多留 14 天、50 MB |
| `fjotur upgrade` | 安裝最新版本，和安裝程式一樣，會用它擁有者的簽章檢查過。1.10.1 或更早的版本，請改成重跑一次安裝指令，見[更新](../README.zh-TW.md#更新) |
| `fjotur run --memory <GiB> [--each 'data/*'] -- <指令>` | 把這個資料夾和一個指令交給運算池當指令工作，`--each` 對到的每個檔案各一個；`--memory` 是一份最多要多少記憶體，交出去之前先列出計畫。指令工作要先[打開](job-contract.zh-TW.md#打開指令工作) |
| `fjotur lend commands` | 讓這台機器執行指令工作；會先說明這代表什麼：它們用你的帳號執行，沒有沙箱。`--off` 關掉。macOS 與 Linux |
| `fjotur wait` / `fjotur get` / `fjotur cancel` `<batch>` | 追蹤一批指令工作 / 把做完的拿回 `./fjotur-out/` / 停掉它 |
| `fjotur jobs status` | 這台機器上正在跑與排隊中的指令工作 |

## 卡住了

- **網頁說「Windows 防火牆要系統管理員同意，才會放行 Fjotur」**:第一台是 Windows,剛才那個系統管理員的視窗被關掉或按了「否」。在網頁按「重試」,這次按「是」。
- **Mac 加入時，終端機說「Fjotur 沒有區域網路的權限」**:「允許」的視窗被按掉了。到「系統設定 > 隱私權與安全性 > 區域網路」,把 Fjotur 打開。不用重打指令，打開後它會自己接著加入。
- **加入時說「連不到 …:那台可能沒開」**:第一台沒開，或兩台不在同一個網路。打開第一台、接到同一個網路就好，它會一直試。
- **加入時連不到第一台**:確認兩台接在同一個網路。有些路由器的「訪客網路」不讓電腦互相連線，換成一般的網路再試。
- **「this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer」**:顯示卡的驅動太舊了。用 NVIDIA App 或到 NVIDIA 官網更新驅動，再貼一次安裝指令。
- **Mac 上 `fjotur leave` 說連不到第一台**:可能是系統問「終端機」要不要找區域網路上的裝置時按了不允許。在第一台打 `fjotur pool remove <這台的名字>`,一樣能把它移出運算池。
- **回答比想像中慢**:看「總覽」,上面有每個裝置放了哪幾層。顯示卡放不下的層會由處理器算，比較慢。AMD 和 Intel 的顯示卡目前還用不到。很長的新問題也要先讀完才會開始寫：在一台 PC 上，由 12 GB 的 NVIDIA 顯示卡和處理器一起跑 Qwen4-35B-A3B,讀約 6,200 個 token 花了 56 秒。
- **M4 的 Mac 讀長文比較慢**:在終端機執行 `xcode-select --install`,會快一點;不裝也能用。
- **下載很久**:模型第一次要下載，網頁上看得到進度。
- **網頁一直停在「第一次啟動，正在測速度」,寫著這台暫時停下來了**:這台在讓給你自己用(全螢幕、用電池，或記憶體比「留給自己」的少)。原因消失後會自己接著測;是記憶體不夠的話，就在同一頁把「留給自己」調低。
- **建立運算池的途中，網頁變成空白**（1.11.3 之前的版本）：這台的記憶體不夠。做法見〈[出問題時](when-it-fails.zh-TW.md#建立運算池的途中網頁變成空白)〉。
- **網頁打不開**，或說要從圖示打開:Fjotur 可能還在啟動，等一分鐘再打 `fjotur open`;如果瀏覽器說讀不到檔案，就打 `fjotur open --no-browser`,把印出的位址貼進瀏覽器(拿到這個位址的人就能用這個網頁，不要給別人看);還是不行，`fjotur status` 會說它現在怎麼樣。
- **其他問題**:先在[出問題時怎麼辦](when-it-fails.zh-TW.md)裡找你看到的訊息。沒有的話，填[回報問題的表單](https://github.com/fjotur/fjotur/issues/new?template=problem.yml),附上 `fjotur status` 印出來的內容。表單是公開的，不想讓人看到的名稱和位址請先拿掉。

## 刪除模型的檔案

下載過的模型會一直留在每一台下載過的電腦上，直到把檔案刪掉。正在執行的模型不能刪，要先在「模型」頁換成別的模型。

接著在第一台電腦的「模型」頁，按那個模型那一列的「刪除檔案」。它會先問一次，並寫出每台電腦會清出多少。
關機的、Fjotur 版本較舊的，還有主人在設定裡自己指定模型資料夾的電腦，檔案會留著。

### 自己動手刪

檔案還留著的電腦，可以自己刪。檔案放在下面的資料夾；主人在設定裡自己指定過的話，就在他指定的那個資料夾：

| 系統 | 資料夾 |
| --- | --- |
| macOS | `~/Library/Caches/fjotur/models/whole` |
| Windows | `%LOCALAPPDATA%\fjotur\models\whole` |
| Linux | `~/.cache/fjotur/models/whole` |

1. 先到「模型」頁，確認運算池不是正在執行這個模型。還在下載的話，按「取消」。
2. 看有哪些檔案。Mac 輸入 `open ~/Library/Caches/fjotur/models/whole` 會打開資料夾；Windows 在 PowerShell 輸入
   `dir "$env:LOCALAPPDATA\fjotur\models\whole"`，Linux 輸入 `ls -lh ~/.cache/fjotur/models/whole`，會列出檔案。
3. 刪掉檔名是「模型名字加一個點」開頭的檔案。例如 Qwen3.8-27B，就是 `Qwen--Qwen3.8-27B.` 開頭的。
   可能不只一個：`.npz` 是模型本身；`.img` 是排好給處理器用的另一份，大小差不多；`.partial` 是還沒下載完的。
   Windows 說檔案正在使用的話，先做第 4 步，再回來刪。
   - Mac：`rm ~/Library/Caches/fjotur/models/whole/Qwen--Qwen3.8-27B.*`
   - Windows：`del "$env:LOCALAPPDATA\fjotur\models\whole\Qwen--Qwen3.8-27B.*"`
   - Linux：`rm ~/.cache/fjotur/models/whole/Qwen--Qwen3.8-27B.*`
4. 輸入 `fjotur install`，讓 Fjotur 重新看一次資料夾。它會重新啟動，正在寫的回答會中斷。

之後想再執行這個模型，就要重新下載。

## 用 Tailscale

在外面也要連回家裡的運算池，現在要用 Tailscale,之後會內建，不用另外裝。

做法:
1. 每一台都到 <https://tailscale.com/download> 下載安裝，打開它，用**同一個帳號**登入(Google、Apple、Microsoft 帳號都可以)。
2. 第一台的運算池改在終端機建立：打 `fjotur pool create --network tailnet`(網頁上還不能選 Tailscale)。其他台加入照上面，網頁的「新增裝置」也會提醒新裝置要裝 Tailscale、用同一個帳號登入。

卡住的話:
- **「Tailscale is not logged in」**:打開 Tailscale,登入，跟其他台同一個帳號。
- **「Tailscale would not forward port 47311」**:打開 Tailscale 的管理頁，確認沒有關掉 Serve。把它說的那一行完整貼給我們。

## 從機器上移除

有三種做法，看你想做到哪裡：

| 指令 | 結果 | 想再回來 |
| --- | --- | --- |
| `fjotur leave` | 這台離開運算池，Fjotur 也停下來。程式和下載的模型都留著 | 在這台執行 `fjotur join`，貼上新的邀請碼 |
| `fjotur uninstall` | 只是停下來，這台仍然屬於運算池 | 執行 `fjotur install`，不用新的邀請碼 |
| `fjotur uninstall --purge` | 整個移除，會先列出清單問過你 | 重新安裝，再加入 |

要整個移除時，請先執行 `fjotur leave`，再執行 `fjotur uninstall --purge`，因為 `--purge` 不會通知第一台。忘了的話，在第一台執行 `fjotur pool remove <那台的名字>`。

在 Windows 上，如果移除的是 1.11.3 或更早的版本，又要重新安裝，請先等 `%LOCALAPPDATA%\fjotur` 這個資料夾不見，通常不到一分鐘，最多約五分鐘。這些版本要到指令結束後才刪最後一些檔案，太早重新安裝，新裝的可能會一起被刪掉。

第一台不能用 `fjotur leave`。在第一台執行 `fjotur uninstall --purge`，整個運算池就結束了。

`--purge` 會從機器上移除這些東西：它的設定（在建立運算池的那台機器上，也包括運算池的金鑰）、下載的模型、安裝的程式、`fjotur` 指令，以及 Mac 上的 Fjotur.app；1.11.0 和更早版本留在暫存資料夾裡的引擎檔也會移除。它會列出每一項和它的大小，先問過你。`uv` 保留的 Python 與下載快取不會刪，因為其他程式可能也在用：`uv cache clean` 可以清空快取。另外有些東西會留著：

- `PATH` 裡放 `fjotur` 指令的資料夾（`~/.local/bin`）。用 `uv` 安裝的其他程式也會用到它，留著沒有壞處。
- 在 Linux 上，「沒登入時服務也繼續執行」的設定。沒有別的服務需要的話，執行 `loginctl disable-linger` 就能關掉。
- 在 Windows 上建立運算池的那台，當時你按「是」允許的 Windows 防火牆規則會留著。它讓同一個網路上的其他機器能連到 TCP 47311 埠，不管是哪個程式在用這個埠。要移除的話，用系統管理員身分打開 PowerShell，執行 `Remove-NetFirewallRule -Name fjotur-meeting-point-47311`。
- 接上運算池的寫程式工具，設定還會指著運算池。Claude Code 和 OpenCode 要用 `fjotur connect` 留下的那份舊檔案蓋回去：`cp ~/.claude/settings.json.before-fjotur-<時間> ~/.claude/settings.json`，`~/.config/opencode/opencode.json` 也一樣。接過不只一次的話，請用最早的那份；第一次接上之前沒有設定檔的話，就把現在這個檔刪掉。之後你自己在那個檔案裡改過的東西會不見，所以請先比對兩份。Codex 只要刪掉 `~/.codex` 裡的 `fjotur.config.toml` 和 `fjotur-instructions.md`，它原本的設定從來沒被動過。
- Fjotur 建置引擎時用的工具 Zig，它的快取也會留著：macOS 和 Linux 在 `~/.cache/zig`，Windows 在 `%LOCALAPPDATA%\zig`。如果你自己也用 Zig，這個資料夾裡可能也有你的檔案，不要沒看過就整個刪掉。

移除一台之後，它會在幾秒內從第一台的「總覽」消失，也連不進來了。如果它退出時第一台剛好關著，請在第一台執行 `fjotur pool remove <那台的名字>`。在「對話」問一題，有回答就是正常的。如果剩下的機器放不下模型，「模型」頁會寫還差多少，要多借一些，或換小一點的模型。

## 系統與驅動程式

- **系統**：在 Apple 晶片的 macOS、有 NVIDIA 顯示卡的 Windows、有 NVIDIA 顯示卡的 Ubuntu 24.04，以及沒有顯示卡的 Ubuntu 24.04（x86_64 與 Arm）上測試過。在 Linux 上，Fjotur 裝成你自己的背景服務，不用 `sudo`，重開機後會自己起來。
- **Linux 桌機**：沒有螢幕的 Linux 機器會一直出借。打字或移動游標時要不要停下來，由你決定：預設不會，要的話在本機網頁的「本機設定」打開「偵測到使用者操作時」。GNOME 和 X11 上的 KDE 看得出你在操作，Wayland 上的 KDE 還看不出來。Wayland 上也看不到全螢幕的視窗，所以會一直出借，直到你暫停它。在跑 GNOME 46 和 KDE Plasma 5.27 的虛擬機上試過，還沒在有人實際使用的 Linux 桌機上試過。
- **NVIDIA 驅動程式**：安裝程式會讀顯示卡的驅動程式支援哪個 CUDA（`nvidia-smi`，右上角）。13.2 以上會裝為 CUDA 13.2 建置的 PyTorch 2.15.0，已在實體顯示卡上檢查過；12.6 到 13.1 會裝為 CUDA 12.6 建置的 PyTorch 2.14.1，還沒在實體顯示卡上檢查；更舊的驅動程式會讓安裝停下，請你先更新驅動程式。
