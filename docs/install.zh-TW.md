[English](install.md)

# 安裝:一台全新的 Mac 或 Windows,15 分鐘內加入池子

這是 2026 年 12 月初的設計，留作紀錄。有幾個部分後來改了：預設用家裡的網路，不是 Tailscale；安裝程式自己帶檢查過的 `uv`，裝的是簽過章的檔；版本發布在 GitHub。要安裝請看 [install-guide.zh-TW.md](install-guide.zh-TW.md)。

只有一個名字:Fjotur。套件名、匯入名、指令都是 `fjotur`。

個人版的過關標準(2026-12-01):不看程式碼,照一頁說明,全新的 Mac 與 Windows 15 分鐘內加入池子並答出一題。
這份是設計;給使用者看的那一頁另外寫(`docs/install-guide.md`)。

## 使用者的步驟

第一台(池子的主人):

1. 貼一行指令(Mac 的終端機、Windows 的 PowerShell)。它裝 `uv`(Python 的安裝工具,連 Python 一起裝)、裝 `fjotur`,
   照這台機器的硬體挑要裝的部分(Windows 有 NVIDIA 卡才裝卡的那份)。
2. 指令檢查 Tailscale:沒裝就說去哪下載;沒登入就說「打開 Tailscale 登入」;每 5 秒再看一次,好了自己往下走。
3. `fjotur pool create`:這台當驅動,也借出這台的運算(先列出打算借出的,主人按 Enter 同意);選模型(預設 1.5B);
   常駐;等第一個模型下載好、前台能回答,印出「接到 app」用的網址與金鑰,以及加第二台要打的指令。

其他台:

1. 同一行安裝指令(同樣會等 Tailscale,要登入同一個帳號)。
2. 在驅動上 `fjotur invite <名字>`,把印出的 `fjotur join fj1....` 貼到這台。
3. `fjotur join` 換到這台的憑證、列出打算借出的(按 Enter 同意)、常駐;等這台的單位被池子排上,說「加入了,借出 X」。

## 各部分

### 安裝指令

- `install.sh`(macOS、Linux)與 `install.ps1`(Windows),放在發布處。只做三件事:裝 uv(用 uv 官方的安裝指令)、
  `uv tool install` 裝 `fjotur`(Python 3.13 由 uv 帶)、執行 `fjotur setup`。之後的檢查與說明都在 `fjotur setup` 裡
  (Python 寫的、有測試),不在兩份殼層腳本裡各寫一次。
- 裝哪些部分(pyproject 的 optional dependencies):
  - `whole`:numpy、ziglang(C 編譯器;Mac 不用等 Xcode 命令列工具那個彈窗,Windows 本來就用它);
  - `front`:transformers、jinja2(分詞;只有驅動要,但哪台會當驅動要等 `pool create` 才知道,所以預設都裝,它不大);
  - `card`:torch 的 CUDA 版(約 2.5 GB,Windows 或 Linux 有 NVIDIA 卡才裝;從 PyTorch 的索引裝)。
- **發布處**還沒定(GitHub 公開 repo 的 release,或 PyPI)。決定之前,安裝指令接受一個 wheel 的網址或路徑。

### `fjotur setup`:裝好就打開網頁(2026-12-13 起)

安裝指令最後執行的 `fjotur setup`,會把主機設成常駐(跟 `fjotur install` 一樣),等本機網頁有回應(最多兩分鐘),再用瀏覽器打開它。主機已經在跑時就不重裝，直接打開網頁。還沒有池子的機器，主機只開網頁，使用者在網頁上建立池子或加入池子(見 web-api.md「還沒有池子時」),不用再開終端機。透過 ssh 或在沒有螢幕的 Linux 上不開瀏覽器，只印出網址;`--no-browser` 也一樣。

### `fjotur setup --check`:檢查這台

以前 `fjotur setup` 做的檢查改到 `--check` 底下。依序檢查並說下一步,每項一行:

1. Tailscale 有沒有裝(Mac 的 App Store 版命令列在 `/Applications/Tailscale.app/Contents/MacOS/Tailscale`,不在 PATH)。
2. 有沒有登入(`tailscale status --json` 的 `BackendState` 是 `Running`),這台在 tailnet 上的位址。
3. 整數引擎編不編得過(`inventory --build`)、這台能借出什麼(`propose`)。
4. 模型資料夾的磁碟剩多少。

### 別台怎麼連到驅動:做成介面

「這台的會合點怎麼讓池子連到」是一個介面,每種網路一個實作。現在只有 Tailscale 一個:`fjotur pool create` 自己開
`tailscale serve --bg --tcp <埠> tcp://127.0.0.1:<埠>`,會合點照舊只聽 127.0.0.1。這樣:

- 不用讓 Python 聽在對外的網卡上,Windows 不會跳出防火牆的詢問;
- mini 上手動開的那條(2026-11-30)就是同一個做法,之後 mini 也改由 Fjotur 開,不再是特例;
- 之後要支援區網(不裝 Tailscale)時,加一個實作就好。

邀請裡的位址是這台的 tailnet 位址(`100.x`)。

### `fjotur pool create` 與 `fjotur join` 要補的

現在 `pool create` 要先手寫好 `[front]` 的設定,寫進去的 `accept_shared_secret` 還是 true;`join` 寫 `weights = []` 而且
不借出任何東西,要使用者自己寫 `[[unit]]`。改成:

- `pool create`:沒有設定就自己寫(機器名、`[front]` 用清單裡選的模型與它的層數、HTTP 的金鑰檔、`[pool]` 的
  `accept_shared_secret = false` 與 `meeting_point = "its own"`),開 Tailscale 那條路,`propose` 出這台的單位給主人確認;
- `join`:`propose` 出單位給主人確認(`--yes` 不問);
- 兩個都在最後等到真的能用才說好:驅動等前台 READY 與第一個模型排上,成員等它的單位出現在池子裡(問會合點)。
  等不到就說卡在哪一步(Tailscale、下載第幾 %、編譯、被拒絕的原因)。

### 模型

`pool create --model <名字>`,預設依這台能借出的記憶體挑:8.1 GiB 以上是 Qwen3.5-4B,4.9 GiB 以上是 Qwen2.5-1.5B,再少是 Qwen2.5-0.5B(8 GB 的電腦是 0.5B)。整數模型檔從 Hugging Face 的
`fjotur` 下載([models.md](models.zh-TW.md)「整數模型檔從哪裡來」);那幾個 repo 公開之前,新機器拿不到整數模型檔,過關標準做不到。

## 怎麼驗

- 自動的:`fjotur setup` 的每項檢查用假的命令列與假的 Tailscale 回答測;`pool create`、`join` 寫出的設定讀得回來,
  跟手寫的一樣。
- 真的機器:一台沒有 Xcode 命令列工具、沒有 Python 的 Mac,與一台新的 Windows(可以是 Windows 沙箱或新的使用者帳號),
  照使用者那一頁做、計時。我們手上沒有全新的機器,這一步要維護者或借一台。

## 還沒定的

- 發布處:公開的 GitHub repo、PyPI,或兩個都要。repo 公開前要掃過歷史裡的個人資料與憑證。
- 整數模型檔放哪裡(已問)。
