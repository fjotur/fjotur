[English](when-it-fails.md)

# 出問題時

先在下面的標題裡找你畫面上看到的那句話，`…` 是每台機器不一樣的部分。每一條會說這句話代表什麼、照順序該做什麼，以及要回報時該附上什麼。這裡的訊息以 1.11.3 版為準，你裝的是哪一版，執行 `fjotur version` 就知道。如果終端機說找不到 `fjotur`，請先開一個新的終端機視窗，因為安裝時用的那個可能還不認得這個指令。

終端機裡的訊息是英文的，所以標題照原文寫；網頁上的訊息則寫中文。

有兩個指令幾乎每種狀況都用得到，在 macOS、Linux 和 Windows 上都一樣：

```bash
fjotur status
```

會說這台機器現在怎麼樣，以及某個部分為什麼在等或停了。

```bash
fjotur logs
```

會印出紀錄檔的最後 40 行。

## 安裝

### 「not installed: this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer」

**代表什麼**：NVIDIA 顯示卡的驅動程式太舊，所以 Fjotur 沒有裝起來。如果這台原本就有舊版，舊版會繼續執行。

**怎麼做**：

1. 更新驅動程式。
   - Windows：用 NVIDIA App，或到 NVIDIA 官網下載。
   - Linux：用發行版自己的驅動程式工具，在 Ubuntu 上是「Additional Drivers」（額外的驅動程式）。
2. 重新啟動電腦。
3. 執行 `nvidia-smi`，右上角的「CUDA Version」要是 12.6 或更新。
4. 再貼一次[安裝指令](../README.zh-TW.md#安裝)。

**還是不行的話，請附上**：`not installed` 開頭的那一整行，以及 `nvidia-smi` 印出來的內容。

### 「not installed: uv could not install it (it says why above)」

**代表什麼**：Fjotur 需要的某個套件下載或安裝到一半停了。負責安裝的程式 `uv` 會在這一行的上面說明原因。

**怎麼做**：

1. 看上面那幾行。常見的原因是網路斷了，或磁碟滿了。
2. 清出一些磁碟空間，或等網路恢復。
3. 再貼一次[安裝指令](../README.zh-TW.md#安裝)。這台機器上原有的設定和模型都會留著。

**還是不行的話，請附上**：從安裝指令開始到最後，安裝程式印出來的全部內容。

### 「Fjotur is kept running, but its page does not answer yet」

**代表什麼**：Fjotur 已經裝好，但等了兩分鐘，本機網頁還沒打開。如果訊息說的是某個連接埠「is another program's on this machine」，那就是網頁要用的位置被別的程式佔住了。

**怎麼做**：Windows 11 請先看「[智慧型應用程式控制](#安裝)」是不是開著：開著時目前還不能用 Fjotur，下面的步驟也沒有用。

1. 訊息有寫連接埠的話，把佔用它的程式關掉，網頁幾秒內就會打開。
2. 沒寫的話，等一分鐘再執行 `fjotur open`。
3. 網頁還是打不開，就執行 `fjotur status`。如果它說 `the host is not running`，請執行 `fjotur install`。

**還是不行的話，請附上**：`fjotur status` 和 `fjotur logs` 印出來的內容。

### Fjotur 裝好了，網頁卻一直打不開，或模型都跑不起來（Windows 11 開著「智慧型應用程式控制」）

**代表什麼**：「智慧型應用程式控制」是 Windows 11 的一項保護，會擋下它不認得、又沒有簽章的程式。Fjotur 用到的一些程式沒有簽章，可能會被擋下，Fjotur 就跑不起來。從 1.12.0 起，安裝程式一開始就會停下來說明；更早的版本會走到最後，只說網頁還沒有回應。

如果是先裝好 Fjotur，這項保護後來才開啟，網頁可能還打得開，但模型跑不起來，`fjotur` 指令可能也不能用。

**怎麼看**：在「開始」功能表搜尋「智慧型應用程式控制」，打開來看。如果是開啟的，很可能就是這個原因。

**怎麼做**：這台電腦目前還不能用 Fjotur，請改用別台。請不要為了 Fjotur 關掉這項保護：Windows 不能只放行一個程式，關掉之後，其他程式也都不會擋了。重新安裝 Fjotur 也解決不了。

要把 Fjotur 從這台移除時，`fjotur uninstall --purge` 可能也會被擋。請改照[移除](#移除)那一節「Fjotur 移除了，卻還在執行，或檔案還在」的步驟做，在這裡一樣有用。先看那裡的「開始之前」，最後「再安裝一次」那步不用做。

（在虛擬的中文 Windows 11 上用 1.11.3 看到的，沒有顯示卡；照那些步驟移除，清得乾淨。在那裡更新到 1.12，試了兩次都失敗，原來的 1.11.3 還在。有 NVIDIA 顯示卡的電腦還沒試過，很可能一樣。）

### 「not installed: another program called fjotur is already here …」（Windows）

**代表什麼**：如果訊息列的是你使用者資料夾裡的 `.local\bin\fjotur.exe`（副檔名可能寫成大寫 `.EXE`），而且你之前移除過 Fjotur，那就是移除時留下的檔案。在打 `fjotur` 會找不到指令的視窗裡，用完整路徑執行移除，就會這樣。安裝程式把它當成別的程式，所以不會動它。畫面最後一行是另一句 `not installed: python.exe -I did not work (why is said above)`，原因在它上面那一行。

**怎麼做**：在 PowerShell 刪掉它，再貼一次安裝指令：

```powershell
Remove-Item -LiteralPath "$env:USERPROFILE\.local\bin\fjotur.exe"
```

如果訊息列的是別的位置，或你從來沒在這台裝過 Fjotur，那就是別的程式，請不要刪。

## 建立運算池

### 「Windows 防火牆要系統管理員同意，才會放行 Fjotur」

在終端機裡是「not yet: Windows Firewall does not let the other machines on this network reach port …」。

**代表什麼**：Windows 跳出視窗請系統管理員同意，但視窗被關掉，或按了「否」。沒有同意的話，其他機器連不到這一台。這項許可只讓同一個網路裡的電腦連進來。

**怎麼做**：

1. 在網頁上按「重試」。用終端機的話，再執行一次 `fjotur pool create`。
2. Windows 詢問時按「是」。

**還是不行的話，請附上**：完整的訊息，以及系統管理員的視窗有沒有出現。

### 「磁碟空間不夠」或「下載失敗」

在「模型」頁是「磁碟還差 …」或「下載失敗」，在終端機裡是「… cannot be had here: …」。

**代表什麼**：模型沒辦法下載到這台機器。訊息後面會寫需要多少空間、現在有多少，或是下載為什麼停了。

**怎麼做**：

1. 磁碟不夠的話，清出那麼多空間，例如[刪掉不再用的模型](install-guide.zh-TW.md#刪除模型的檔案)。連線中斷的話，確認這台機器能上網。
2. 等一下。Fjotur 會自己再試，一開始隔幾分鐘，之後最長隔半小時，並從已經下載的地方接著下載。想讓它馬上再試，就執行 `fjotur install`，它會重新啟動。
3. 不想清空間的話，換一個比較小的模型。
4. 如果訊息說檔案的 `sha256` 不是預期的那個（not the pinned），代表下載到的檔案跟 Fjotur 要的不一樣。這個檔案不會被拿來用，等下去也不會好，請回報。

**還是不行的話，請附上**：完整的訊息，以及 `fjotur logs FAILED -n 100` 印出來的內容。

### 新裝的 Windows 下載不了模型

```
… cannot be had here: … from https://huggingface.co/…: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1035)> …
```

1.11.3 和更早的版本會遇到。上面是 `fjotur status` 印出的訊息；網頁上寫的是「下載失敗」，後面接同一段英文。

**代表什麼**：Windows 還沒存下確認這個網站身分用的根憑證。

**怎麼做**：

1. 在那台電腦上打開 Windows PowerShell，執行下面這行。它只是向那個網站要一次網頁，Windows 就會存下這張憑證。

   ```powershell
   Invoke-WebRequest -UseBasicParsing https://huggingface.co
   ```

2. 執行 `fjotur install`。Fjotur 會重新啟動，並馬上再下載。

**還是不行的話，請附上**：完整的訊息，以及 `fjotur logs FAILED -n 100` 印出來的內容。

不要關掉憑證檢查，也不要安裝別人傳給你的憑證。

### 「這台暫時停下來了」

在終端機裡是「stepping aside: …」，或「not started: this machine is short of memory」。

**代表什麼**：東西沒有壞，是這台機器先讓給你自己用。可能是有程式在全螢幕、正在用電池、你按了暫停或正在使用這台，也可能是剩下的記憶體比你留給自己的少。訊息裡會寫是哪一種。

**怎麼做**：

1. 離開全螢幕、接上電源；如果是你暫停的，就執行 `fjotur resume`。之後 Fjotur 會自己接著做。
2. 如果是記憶體不夠，先關掉一些程式。
3. 還是不夠的話，到這台的網頁，把「記憶體」底下的「留給自己」調低，或換一個比較小的模型。1.12 起，在運算池的第一台機器上，也可以執行 `fjotur pool create --keep-free-gib 2`，數字是要留的 GiB。

**還是不行的話，請附上**：`fjotur status` 印出來的內容，以及這台機器有多少記憶體。

### 建立運算池的途中，網頁變成空白

也可能一直停在「第一次啟動，正在測速度」。1.11.3 之前的版本會這樣，請[更新](#更新)到 1.11.3 或之後的版本，網頁就會寫出還差多少。不過，已經用太少的記憶體建好的運算池不會跟著改變；更新之後還是沒有開始運作的話，請照下面的步驟做。

**代表什麼**：剩下的記憶體比你留給自己的少，所以 Fjotur 先把模型停下來，但網頁沒辦法顯示這個狀況。我們在 6 GB 和 8 GB 的電腦上看過，其他電腦也可能會這樣。運算池已經建好，只是沒有開始運作。

**怎麼做**：

1. 先關掉佔記憶體的程式，再用文字編輯器打開 `host.toml`。這個檔案在 Linux 的 `~/.config/fjotur`、macOS 的 `~/Library/Application Support/fjotur`，或 Windows 的 `%APPDATA%\fjotur`。
2. 看 `[[unit]]` 底下的 `memory_gib`。這裡記的是按「建立」時，扣掉留給自己的之後還剩多少記憶體，之後關掉其他程式也不會變。用最小的模型時，小於 1.2 就改成 1.2；用其他模型時，填下載的大小加六分之一，再加 0.5 GB（只用最小的模型試過）。
3. 記憶體約 6 GB 的電腦，還要在檔案最後加上這兩行。如果檔案裡已經有 `[yield]` 這一行，就改它下面的 `keep_free_gib`，不要再加一次。

   ```toml
   [yield]
   keep_free_gib = 2.5
   ```

4. 開一個新的終端機視窗，執行 `fjotur install`，它會重新啟動 Fjotur。網頁會恢復，再過約半分鐘模型就能回答。

如果網頁又變成空白，就加上第 3 步那兩行，或把裡面的數字再改小一點，不過其他程式能用的記憶體也會變少。（在 Ubuntu 24.04 用最小的模型試過：6 GB 是四個步驟都做，8 GB 沒有做第 3 步。在 8 GB 的虛擬 Mac 上，用終端機建立的運算池，留給自己 2、借出 1.7 就可以，只把留給自己的調低則沒有用；那次不是改檔案，是用別的方式設定的。Windows 沒有試）

**怎麼避開**：按「建立」之前，先在同一頁把「留給自己」填小一點。用最小的模型時，6 GB 的電腦填 1，8 GB 的 Mac 填 1.5 就夠了。所以請在網頁上建立：終端機的 `fjotur pool create` 不會問這一項，在 8 GB 的 Mac 上會建出沒辦法開始運作的運算池。（6 GB 是在 Ubuntu 24.04 試的；8 GB 的 Mac 是 macOS 27 的虛擬機，開著 Safari 試的）

**還是不行的話，請附上**：`fjotur status` 印出來的內容，以及這台機器有多少記憶體。

### 按「建立」之後，寫著「還要再提供 …，才放得下 …」

**代表什麼**：扣掉你留給自己的，現在空著的記憶體放不下這個模型，所以沒有建立運算池，也沒有東西需要復原。（1.11.3 起）

**怎麼做**：

1. 關掉佔記憶體的程式。剛開機的 8 GB Mac 可能會差 0.1 到 0.4 GB，這時請把瀏覽器整個結束，再從選單列的圖示重新打開 Fjotur 的網頁，並再填一次「留給自己」，因為它會回到預設值。只關掉瀏覽器的其他分頁，或關掉地圖、音樂這類小程式，都不夠。
2. 看一下「留給自己」填了多少。用最小的模型時，8 GB 的 Mac 填 1.5，6 GB 的電腦填 1 就夠了。
3. 再按一次「建立」。就算記憶體已經夠了，那句話也會留到你再按一次為止。

只照畫面寫的數字把「留給自己」調低，不一定夠，因為空著的記憶體會一直變動；而且你其他的程式能用的記憶體也會變少。（Mac 是開著 Safari 的虛擬機。結束 Safari 試過兩次：重新填好 1.5 的那次建成了，沒有重填的那次沒建成；照畫面的數字調低試過一次，沒有成功。6 GB 和 8 GB 的 Ubuntu 虛擬機上，不夠時會擋下、夠的時候建得成，也都試過。Windows 上記憶體剛好夠的情形沒有試）

**還是不行的話，請附上**：網頁上寫的內容，以及這台機器有多少記憶體。

### 三台電腦各有 8 GB 顯示卡，借出的明明夠，卻寫著「還要再提供 …，才放得下 Qwen/Qwen4-35B-A3B。」

**代表什麼**：三台電腦各有一張 8 GB 的 NVIDIA 顯示卡時，Fjotur 可能會漏掉一種放得下 Qwen4-35B-A3B 的分法，就說記憶體還不夠。這是 Fjotur 的錯，是計算時發現的。兩台電腦沒有發現這種情形。三台都是 12 GB 顯示卡時，只有 4 位元版本、而且顯示卡已被其他程式用掉不少時才會遇到，處理方法相同。

**怎麼做**：在三台各自的網頁打開「本機設定」，把借出的主記憶體調到 8 GiB 以上。三台都要調，只調一台可能不夠。4 位元版本把長度設成 32K 的話，要借 9 GiB 以上。

如果有哪一台借不出這麼多，請在「模型」頁換一個小一點的模型。

## 加入

### 「連不到 …：那台可能沒開，或不在同一個網路上；會繼續試」

**代表什麼**：這台找不到建立運算池的那一台（下面叫它「第一台」）。邀請碼還沒有用掉，Fjotur 也會一直試。

**怎麼做**：

1. 到第一台確認它開著、沒有睡著，而且在那台執行 `fjotur status` 時沒有出現 `the host is not running`。
2. 把兩台接到同一個網路。路由器的訪客網路常常不讓電腦互相連線，請改用一般的網路。
3. 第一台是 Windows 的話，確認建立運算池時有同意放行防火牆（見上面）。
4. 兩台不在同一個地方的話，運算池需要 [Tailscale](install-guide.zh-TW.md#用-tailscale)。

邀請碼從產生起一小時內有效。在這之前連得到第一台的話，不用再執行一次 `fjotur join`，它會自己加入。超過一小時，就要在第一台產生新的邀請碼，再用它執行 `fjotur join`。

**還是不行的話，請附上**：兩台各自的 `fjotur status` 印出來的內容，以及它們各用什麼方式連線（網路線、Wi-Fi 或 Tailscale）。

### 「Fjotur 沒有區域網路的權限」（Mac）

**代表什麼**：macOS 問過要不要讓 Fjotur 尋找區域網路上的裝置，但沒有得到允許。

**怎麼做**：

1. 打開「系統設定 > 隱私權與安全性 > 區域網路」。
2. 把 Fjotur 打開，它就會自己接著加入。

**還是不行的話，請附上**：macOS 的版本，以及 `fjotur status` 印出來的內容。

### 「not joined: the pool did not take the invite: it is used up, has ended, or is not this pool's」

**代表什麼**：一個邀請碼只能用一次，而且有時間限制。如果訊息說的是邀請碼「is not whole」，那就是有一部分沒複製到。

**怎麼做**：

1. 沒複製完整的話，從 `fj1.` 開始到最後全部複製，再執行一次 `fjotur join`。
2. 不是的話，到第一台（建立運算池的那一台）產生新的：在網頁按「新增裝置」，或在終端機執行 `fjotur invite <machine>`，`<machine>` 是要加入的那台的名字。
3. 在要加入的那台執行 `fjotur join`，它問的時候貼上新的邀請碼。

**還是不行的話，請附上**：那句訊息，以及第一台上 `fjotur status` 印出來的內容。邀請碼不要附。

## 寫程式的工具

### 「the pool's API is not on this machine: …」

在「API 存取」頁是「這台電腦還不能使用 API」。寫程式的工具可能只會說連不上。1.11 以前的版本，訊息是「this machine runs no LLM entry; the pool's is on its driver …」。

**代表什麼**：你自己的每一台電腦加入運算池後，都能在自己的位址使用 API，但這一台現在還不行。訊息的後半句會說原因。

**怎麼做**：

1. 「the API is off for this machine」：這台是在 1.12 之前加入的。請到第一台（建立運算池的那一台），在「API 存取」頁打開，或執行 `fjotur pool api <machine> on`，`<machine>` 是這台的名字。
2. 「update it first」或「this machine runs no LLM entry」：先更新第一台的 Fjotur，再更新這一台。
3. 「another program on this machine listens at the API's port」：把占用 47312 這個連接埠的程式關掉。
4. 「has not been reached yet」：確認第一台開著，再等半分鐘。
5. 「this machine only lends」：這台是當成別人的電腦邀請進來的，不能使用 API。
6. 接著在你寫程式的那台電腦上執行 `fjotur connect claude-code --write --check`。用 OpenCode 或 Codex CLI 的話，把 `claude-code` 換成 `opencode` 或 `codex`。

**還是不行的話，請附上**：`check:` 開頭的那幾行，以及兩台的 `fjotur status` 印出來的內容。

### 「window: failed, … positions; Claude Code needs at least 8192」

`fjotur connect claude-code` 也會說「The window is too small for Claude Code」，Claude Code 自己則會說「Prompt is too long」。

**代表什麼**：模型一次能讀的長度太短。用 1.10.1 或更早的版本建立的運算池，長度可能還是 2,048。

**怎麼做**：

1. 到建立運算池的那一台，打開「模型」頁，把這個模型的上下文長度設成 8K 以上。8K 只夠確認接得上，要真的改專案的話，放得下就選 64K。放不下的話，多借一些記憶體，或換一個比較小的模型。Qwen2.5 14B 和 32B 最多只有 2,048，所以寫程式的工具沒辦法用它們。
2. 工具不會自己跟著改成新的長度，所以要在同一台上重新設定一次。用 OpenCode 或 Codex CLI 的話，把 `claude-code` 換成 `opencode` 或 `codex`：

   ```bash
   fjotur connect claude-code --write --check
   ```

3. 如果是聊了很久才出現「Prompt is too long」，那是長度用完了，請用 `/clear` 開始新的對話。

**還是不行的話，請附上**：`check:` 開頭的那幾行、工具的名稱和版本，以及模型的名稱。

### 「This pool remembers no conversation between turns」

在「模型」頁是「每輪重讀」。

**代表什麼**：工具可以用，但每一輪都很慢。寫程式的工具每一輪都會把整段對話送過來，而運算池沒有多的記憶體把對話記住，所以每次都要從頭讀過。

**怎麼做**：

1. 看訊息的最後面。如果把上下文長度改短就有空間，那裡會寫出是多長。到「模型」頁改成那個長度，但要給 Claude Code 用的話，不要低於 8K。
2. 多借一些記憶體，或換一個比較小的模型。
3. 也可以要求運算池固定留下一段對話的空間，[做法在這裡](host.zh-TW.md#記住對話)。

**還是不行的話，請附上**：那句訊息、`fjotur pool` 印出來的內容，以及第一輪和第二輪各花了多久。

## 更新

### 「not upgraded: …」

如果是貼安裝指令，這些訊息大多會改以「not installed: …」開頭。連不到下載頁面或下載中斷時，看到的則是 `curl`（macOS、Linux）或 PowerShell（Windows）自己的錯誤訊息。

**代表什麼**：新版沒有換上去。你的設定和模型都還在。該做什麼要看後面接的是哪一句：

| 訊息裡寫的 | 怎麼做 |
| --- | --- |
| 「the download page cannot be reached」或「broke off」 | 確認這台機器能上網，晚一點再更新一次 |
| 「the Fjotur that ran here did not end, so the new version was not started」 | 重新啟動電腦並登入，再執行一次同樣的指令。在那之前舊版會繼續執行 |
| 「the new version's host did not come up」，而且有「is put back」 | 已經換回原本的版本。執行 `fjotur status` 確認，並且回報。訊息最後也會請你貼安裝指令，但結果多半一樣 |
| 「uv could not install it (it says why above)」 | 照[前面那一條](#not-installed-uv-could-not-install-it-it-says-why-above)做，再更新一次 |
| 「could not be started again either」 | 重新啟動電腦並登入，再執行 `fjotur install` |
| 「What was offered is not what Fjotur's owner signed」或「is not the file release … signed」 | 先不要再安裝 Fjotur，並且[私下回報](../SECURITY.zh-TW.md) |

運算池裡的每一台都要更新，做法是：

- **原本是 1.11.0 或之後的版本**：執行 `fjotur upgrade`。
- **原本是 1.10.1 或更早的版本**：請再貼一次[安裝指令](../README.zh-TW.md#安裝)。在 Windows 上，那些版本的 `fjotur upgrade` 可能會失敗。

**還是不行的話，請附上**：指令印出來的全部內容、原本的版本（`fjotur version`），以及 `fjotur logs` 印出來的內容。

## 移除

### Fjotur 已經移除，系統卻還一直嘗試啟動它（Linux）

**代表什麼**：`fjotur uninstall --purge` 刪掉了檔案，但沒能停掉背景服務，而且沒有告訴你。這時已經沒有 Fjotur 的程式在跑，只是系統每 30 秒會再試著啟動一次。

**怎麼做**：先執行 `systemctl --user list-units --all | grep fjotur`，看它還在不在。還在的話，依序執行：

```bash
systemctl --user stop fjotur-host.service
rm -f ~/.config/systemd/user/default.target.wants/fjotur-host.service
systemctl --user daemon-reload
```

（我們在 Ubuntu 24.04 上刻意讓停止失敗，用這三行指令就停掉了。）

**還是不行的話，請附上**：第一個指令印出來的內容，以及你的 Linux 版本。

### Fjotur 移除了，卻還在執行，或檔案還在（Windows，用 1.11.3 或更舊的版本移除）

**代表什麼**：移除到一半時，Windows 又把 Fjotur 叫起來，所以有些檔案刪不掉。再移除一次也收不完，重新開機後再移除也一樣。

如果安裝等了很久，最後出現 `not installed: the new version's host did not come up (it did not say so within 10 minutes); its log says more`，而你之前移除 1.11.3 時失敗過，也是這個原因；照下面的步驟清乾淨，再裝一次。

**開始之前**：先不要安裝新版，直接裝會等 10 分鐘以上，然後失敗。如果已經試著裝過，而且失敗了，照下面同樣的步驟做就好。下面的步驟會刪掉 Fjotur 放在這台電腦上的所有東西，跟原本的移除一樣。

- 如果運算池是在這台建立的，整個運算池都會消失，包括成員、邀請、名片和紀錄，寫程式的工具用的金鑰也會失效。其他電腦要重新加入新的運算池。
- 下載好的模型很大。想留著的話，先把 `%LOCALAPPDATA%\fjotur\models` 複製到別的地方。

**怎麼做**：先在 PowerShell 刪掉負責啟動 Fjotur 的兩個排程。已經不在的那個會顯示錯誤，沒有關係。

```powershell
schtasks /Delete /TN "fjotur host" /F
schtasks /Delete /TN "fjotur tray" /F
```

刪掉排程以後，不要再執行 `fjotur uninstall`。它找不到排程就會停在 `schtasks /Delete failed`，什麼都不會刪。請直接照下面的步驟做。

接著存好其他工作，重新開機，再刪掉下面這些，有的才刪：

- `%APPDATA%` 和 `%LOCALAPPDATA%` 裡的 `fjotur` 資料夾，以及名稱以 `fjotur-removed-` 開頭的資料夾
- `%USERPROFILE%\.local\bin\fjotur.exe` 這個檔案

如果運算池是在這台建立的，當時允許的 Windows 防火牆規則還會留著，同一個網路上的其他電腦仍然連得到那個埠。要移除的話，用系統管理員身分打開 PowerShell，執行下面這行（運算池用的是別的埠，就把 47311 換成那個號碼）：

```powershell
Remove-NetFirewallRule -Name fjotur-meeting-point-47311
```

清乾淨之後，再安裝一次。

（在虛擬的 Windows 11 上試過：刻意讓 1.11.3 移除失敗，照這些步驟做完，就能重新安裝。先試著裝新版、失敗以後再照著做，也可以；那時兩個排程都還在，用上面那兩行就刪掉了。）

**還是不行的話，請附上**：哪一個刪不掉，以及 Windows 顯示的訊息。

## 模型

### 「跑不起來，已換回 …」

**代表什麼**：運算池跑不動你選的模型，所以換回原本的那個。旁邊那行會說原因：「… 再借 … 就放得下」、「現在這些裝置跑不了這個模型」，或「30 分鐘內沒有準備好」。

**怎麼做**：

1. 有寫還差多少的話，到那台的網頁多借那麼多，或再加一台機器，然後重新選這個模型。
2. 這些裝置跑不了的話，換一個比較小的模型。
3. 時間內沒有準備好的話，確認每一台都開著、沒有暫停，再選一次。

**還是不行的話，請附上**：模型的名稱、旁邊那行字，以及 `fjotur pool` 印出來的內容。

### 「運算池還有工作在跑，等做完再換模型。」

在終端機看到的是「a request is being answered, or a batch runs or waits: the model it needs stays; try again once they end」。

**代表什麼**：還有工作要用現在這個模型。1.11.0 和更早的版本，批次做完之後最久 30 天（試做的是 7 天）也會誤說成這樣。資料不會壞，模型也照常回答。

**怎麼做**：

1. 看「工作」頁，還有在跑的就等它做完，或取消它。
2. 沒有東西在跑的話，請[更新](#更新)到 1.11.1 或之後的版本，就可以換模型了。想留在現在的版本，就先匯出需要的結果，因為 Fjotur 停掉之後網頁打不開，再照第 3 步做。
3. 在第一台停掉 Fjotur，把檔名以 `batches.db` 開頭的檔案全部一起移走，再啟動。`fjotur uninstall` 只會停掉 Fjotur，什麼都不刪；不要加 `--purge`。

   Mac：

   ```bash
   fjotur uninstall
   mkdir -p ~/fjotur-batches
   mv ~/Library/Application\ Support/fjotur/batches.db* ~/fjotur-batches/
   fjotur install
   ```

   Linux：

   ```bash
   fjotur uninstall
   mkdir -p ~/fjotur-batches
   mv ~/.config/fjotur/batches.db* ~/fjotur-batches/
   fjotur install
   ```

   Windows（還沒試過）：在 `%APPDATA%\fjotur` 做同樣的事。
4. 換模型。之後批次清單會是空的。想再看舊的批次，就執行 `fjotur uninstall`，把新的 `batches.db` 檔案移開，把舊的全部移回去，再執行 `fjotur install`；之後又會換不了模型。

**還是不行的話，請附上**：`fjotur version`、「工作」頁的畫面，以及最後一個批次是什麼時候做完的。

### 「這個模型現在沒有在執行。」

從 API 用的話是「this model is not served right now」，括號裡會寫原因。

**代表什麼**：現在沒有機器可以跑這個模型，或是記憶體不夠。

**怎麼做**：

1. 看「總覽」，把離線的機器打開，暫停的恢復提供。
2. 在建立運算池的那一台執行 `fjotur pool`，`not served` 的旁邊會寫原因。
3. 記憶體不夠的話，多借一些，或換一個比較小的模型。
4. 模型旁邊寫著「版本不同，請先更新」的話，把每一台都[更新](#更新)到同一版。

**還是不行的話，請附上**：`fjotur pool` 印出來的內容，以及每一台的 `fjotur status`。

### 「this model is not served right now」，而且 `fjotur status` 寫著「stepping aside」

**代表什麼**：Fjotur 認為記憶體不夠，先把模型停掉，留給你自己用。1.11.0 在 16 GB 以下的電腦上，模型明明放得下也可能這樣，而且可能不會自己回來。我們看到的都是用 1.10.1 建立的運算池，更新之後借出的量不變；1.11.0 新建的用最小的模型試過一次，沒有停。1.11.1 裡，模型比借出的記憶體小很多時，比較不會被停掉；8 GB 的電腦，或模型跟借出的記憶體差不多大時，還是可能這樣。

**怎麼做（1.11.1 起）**：把借出調小已經沒有幫助。請先空出記憶體，下面任何一種都可以：

1. 關掉一些程式。
2. 到「模型」頁換小一點的模型（要先下載好）。
3. 少留一點給自己：到本機網頁的「本機設定」>「記憶體」，把「留給自己」調低。這樣你其他的程式能用的記憶體會變少；我們試的時候從 4 GB 改成 1 GB 就夠了，中間的數字沒有試過。

1.11.3 起，只用第 3 種就可以：只要空間夠，模型幾秒內就會回來。畫面第一次寫的「還差多少」可能少算約 0.25 GB；如果模型沒有回來，畫面會改寫成新的數字，再照新的數字調低一次。還是沒有回來就再往下調；8 GB 的 Mac 可能要調到 1.5 GB。這種 Mac 請不要調到 1.5 GB 以下：還是沒回來就先關掉其他程式，再不行就是記憶體不夠，請改用記憶體大一點的電腦。（在 6 GB 的 Ubuntu 虛擬機上試過，其中再調低一次的情形只試過一次）

用前兩種做法時，或在 1.11.1、1.11.2 上不管用哪一種，空出來之後都要執行 `fjotur install` 讓 Fjotur 重新啟動。只要記憶體夠，模型一分鐘內就會回來。沒有先空出記憶體的話，執行它沒有用：我們試的時候，23 秒後模型又停了。如果 `fjotur status` 裡處理器那一行的 GiB 比模型需要的少（最小的模型要 1.2），代表建立運算池時沒剩多少記憶體，借出的量也要一起調高：請照[網頁變成空白](#建立運算池的途中網頁變成空白)那一條的步驟做，網頁沒有空白也一樣。

記憶體小的電腦，請不要等模型自己回來。除了模型和你留給自己的，還要再多空出約 2 GB，它才會自己回來；8 GB 以下的電腦，就算把其他程式全部關掉，也可能湊不到這麼多。我們在 8 GB 的電腦上用預設的設定試，其他程式關掉 18 分鐘後，模型還是停著。16 GB 的電腦則是約 12 分鐘後自己回來。（都是在虛擬機上用最小的模型試的：16 GB 是 macOS，6 GB 和 8 GB 是 Ubuntu；Windows 沒有試）

**怎麼做（1.11.0）**：這兩個在 macOS 和 Linux 上試過有效，Windows 沒試過。

1. 把借出的記憶體調小：本機網頁的「本機設定」>「借出」，再按「套用」。模型半分鐘內就回來，同樣的情況再來也沒有停（用最小的模型試的，macOS 借出 2 GB、Linux 借出 1 GB，其他模型沒試過）。借出的量要放得下你用的模型。
2. 或執行 `fjotur install`。模型也會回來，但之後可能再停。

**還是不行的話，請附上**：`fjotur status`，以及 `fjotur logs` 印出來的內容。

### 「every seat of … is taken, and the wait for one is reckoned at …」

**代表什麼**：可以回答的位子都有人在用。一個回答要四分鐘以上時，上一個回答剛結束的那一刻也可能這樣說，其實位子馬上就會空出來。寫程式的工具會立刻送出下一個請求，所以最容易碰到。

**怎麼做**：隔一兩秒再送一次。一直被拒絕的話，就是真的有別的請求在回答，請等它做完。

**還是不行的話，請附上**：完整的訊息，以及 `fjotur status` 印出來的內容。

### 選單列上看不到 Fjotur 的圖示（Mac）

**這是什麼意思**：Fjotur 多半還在跑，只是圖示被螢幕上方的瀏海擋住了。選單列的圖示太多時，瀏海右邊放不下，而 macOS 會把剛啟動的圖示排在最左邊，最先被擋住。Fjotur 重新啟動或更新之後可能會這樣。

**怎麼辦**：

1. 打開 Fjotur 的網頁：執行 `fjotur open`。打得開就表示 Fjotur 在跑，跟看不看得到圖示無關。
2. 關掉一兩個在選單列有圖示的程式，直到看得到 Fjotur 的圖示。
3. 按住 Command 鍵，把它往右拖。程式不能自己決定圖示的位置；從 1.11.1 的下一版開始，macOS 會記住你拖到的位置。

**還是不行的話，請附上**：`fjotur status` 印出來的內容，以及你的選單列有幾個圖示。

## 回答很慢

### 「found …: Fjotur does not use it yet, and computes on the processor here」

這是安裝程式說的，說完會繼續安裝。沒有任何訊息時，回答也可能很慢。

**代表什麼**：Fjotur 還不能用這張顯示卡，例如 AMD 或 Intel 的，所以改由處理器計算。就算是 NVIDIA 顯示卡，模型在卡上放不下的部分也會由處理器計算。

**怎麼做**：

1. 看「總覽」，上面有每個裝置放了哪幾層。
2. 如果模型有很多層在處理器上，換一個比較小的模型，或加一台有 NVIDIA 顯示卡的機器，或 Apple 晶片的 Mac。
3. 如果只有第一個字很慢，那是運算池在讀很長的內容。要是對話的每一輪都這樣，請看[「This pool remembers no conversation between turns」](#this-pool-remembers-no-conversation-between-turns)。

**比預期慢很多的話，請附上**：`fjotur pool` 印出來的內容，每台機器的處理器、顯示卡和記憶體，模型的名稱，以及每秒幾個 token。

### 這次啟動之後，寫字比平常慢很多（Windows，NVIDIA 顯示卡）

**代表什麼**：Fjotur 偶爾會在某次啟動後一直寫得比較慢，同樣的回答要多花約三成時間。我們只在一台電腦上看過，原因還沒找到。

**怎麼做**：等手上的回答寫完，執行 `fjotur install`，它會重新啟動 Fjotur。重新啟動後通常就會恢復。正在寫的回答會中斷。

**還是一樣慢的話，請附上**：`fjotur version` 和 `fjotur pool` 印出來的內容、顯示卡的型號，以及平常和現在每秒各幾個 token。

## 回報

請填[回報問題的表單](https://github.com/fjotur/fjotur/issues/new?template=problem.yml)，用英文或繁體中文都可以。送出的內容是公開的。表單會問：

- 畫面上的那句話，要完整複製；
- 版本，也就是 `fjotur version` 印出來的內容；
- 系統，也就是每台機器用的是 macOS、Windows 還是 Linux，以及它的版本；
- 機器，也就是每一台的處理器、顯示卡和記憶體，以及哪一台建立了運算池；
- 出問題的那台上，`fjotur status` 印出來的內容；
- 出現之前你做了什麼，以及上面那一條請你附的東西。

**送出前，把要貼的內容從頭看過一遍，並拿掉這些**：

- 邀請碼，也就是 `fj1.` 開頭的那一行；
- 金鑰，包括 `fjotur pool create` 最後印出來的那個，和寫程式工具設定檔裡的那個；
- 你的對話，以及你檔案裡的內容；
- 紀錄檔裡你可能沒想到的內容：它會有機器名稱、位址，以及含有你帳號名稱的資料夾路徑。出錯的地方還可能帶到當時正在處理的一小段內容；
- 不想公開的名稱和位址。機器名稱可以改寫成 `driver.example`，位址改寫成 `192.0.2.7`。

如果已經把邀請碼或金鑰貼出去，只刪掉是不夠的。API 金鑰請到「API 存取」頁按「重新產生」。舊的會立刻失效，連著的工具要再設定一次。還沒有人用過的邀請碼，請在建立運算池的那一台執行 `fjotur pool remove <machine>`，把那台移出去。

安全問題請[私下回報](../SECURITY.zh-TW.md)，不要開 issue。
