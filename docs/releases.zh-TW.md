[English](releases.md)

# 版本與發布

Fjotur 是 brunna 的 service project,也是開源的套件 `fjotur`。兩邊看的是同一個版號。

## 版號:`v主.次.修`

- **主版號 = brunna 服務的介面版本**(`brunna-service.yaml` 的 `interface`)。拿掉或改變現有的工具、指令、參數、回傳欄位的意思,
  才升主版號,`interface` 也一起升;舊的呼叫方要改程式。
- **次版號**:加新的工具、指令、可選參數、回傳欄位,舊的呼叫方照常能用。
- **修版號**:只修錯,外面看得到的行為不變(或回到文件寫的樣子)。

版號只寫在 `pyproject.toml` 一處;`fjotur version` 與 MCP 的 `serverInfo.version` 都讀它。

## 怎麼發

平時,每個合併進 main 的改變都要能照原樣發出去,所以:

- 使用者看得到的改變,在合併它的那個 commit 裡,到下面「各版」的「待發」段寫一行,中英兩版都寫。在真的機器上跑過之後,行尾加上「(真機驗過)」;沒有這個標記的,表示只有測試驗過。
- 還沒在真的機器上驗過的功能先關著,使用者碰不到,驗過才打開,這樣 main 隨時都能發。
- 版號與 tag 只由發版的人改,不會有兩個版本同時在發。

1. 要發的東西都已經合併進 main、推上去,「待發」的每一行都標了真機驗過(手上沒有那種真機時，寫明是在什麼上驗過，例如「在虛擬機上驗過」,由 Product 決定能不能就這樣發),而且 main 部署過、跑得動(brunna 上開著的 session 直接跑 main 的 HEAD)。main 公開之後，在公開 repo 對它手動跑一次 `install-check`,讓 Mac、Windows、x86_64 與 Arm 的 Linux 都裝這個 commit 打包的 wheel(`gh workflow run install-check.yml -R fjotur/fjotur --ref main -f checkout=true`),四台都過才往下做。
2. 在一個分支上把 `pyproject.toml` 的版號改成新的,`uv lock`,把「待發」段的標題改成這一版的版號與日期,整理成給使用者看的說明,在它上面再開一個空的「待發」段,合併進 main。
3. 在那個提交上打 tag `v<版號>`(附註 tag,說明寫這一版的重點),推 tag。
4. **發出去的 tag 不移動、不刪除。** 發錯了就發下一個修版號。
5. 在公開的 repo(`fjotur/fjotur`)推 tag 後,`.github/workflows/release.yml` 自己做 GitHub release:`uv build` 出 wheel,
   `install/release.py` 寫出兩份安裝腳本(`FJOTUR_SOURCE` 釘到這一版的 wheel 在 release 上的網址,`FJOTUR_RELEASE` 是這個 tag,
   `FJOTUR_CHECKER` 是驗章與安裝的程式),以及三份套件清單 `pylock.none.toml`、`pylock.cu126.toml`、`pylock.cu132.toml`(沒有顯示卡、
   各種 CUDA 各一份，每個檔的網址與 sha256,從 `uv.lock` 用 install.sh 釘的那一版 uv 匯出;uv 版本不對就不寫),一起掛成**草稿**的 release。
   草稿沒有人裝得到。
   README、安裝說明與下載頁的指令都指向 `https://github.com/fjotur/fjotur/releases/latest/download/install.sh`
   (Windows 是 `install.ps1`),所以裝到的永遠是最新的 release。release 的說明就是 tag 的說明,要寫給使用者看。
   tag 必須等於 `pyproject.toml` 的版號,不一樣就不發。私有的 repo 推 tag 不會觸發它。不經 PyPI:那裡的 `fjotur`
   只佔名字(0.0.1),沒發布過的安裝腳本沒有用 FJOTUR_SOURCE 指定 wheel 時什麼都不裝,所以要裝真的版本,一定要用 release 上的安裝腳本。
6. **主人自己對過再簽、再發**:在主人的 Mac 上跑 `python3 install/sign_release.py v<版號> --key <簽章金鑰的檔>`。它下載草稿的
   檔案，從 tag 那個 commit 的乾淨匯出自己再建一次(wheel、原始碼包、兩份安裝腳本在哪裡建都一模一樣;hatchling 與建置用的 Python 都釘了版本，見 `sign_release.py` 的 `BUILD_PYTHON`:原始碼包是 Python 壓縮的,3.14 與 3.15 壓出來不一樣),
   有一個位元組不同就停下來、不簽。都一樣才寫出清單 `manifest.json`(每個檔的大小與 sha256、版號、發布與到期時間),
   請主人輸入金鑰的密碼簽名，用安裝程式那份程式驗過簽章，才把清單與簽章掛上去、把草稿發出去。要 git、登入過的 gh、ssh-keygen,
   以及 install.sh 釘的那一版 uv 排在 PATH 最前面(版本不對，重建時就不寫套件清單)。tag 只在公開的 repo 上:公開 repo 還不是這個
   資料夾的 origin 時，加 `--repository <公開 repo 的 clone>`,不然 gh 會到私有的 repo 找草稿，也找不到 tag。清單的簽章 90 天後到期;到期前再跑一次同樣的指令(同一版、重簽)就延長。
   **簽章金鑰**(`release_manifest.TRUSTED`,2026-12-13 起):兩把有密碼保護的 ed25519 軟體金鑰，簽發布用的 `fjotur-release`
   在主人的 Mac 上，備用的 `fjotur-release-spare` 私鑰不放在同一台機器。之後換成硬體金鑰(FIDO2,ssh-keygen 要 Homebrew 的
   `openssh`,Mac 內建的不支援):新的公鑰加進 `TRUSTED`,由現在的金鑰簽那一版，裝過那一版的機器才認得新金鑰;舊的公鑰
   再隔一版拿掉。
7. **在乾淨的機器上裝一次**:發布後會自動跑 `install-check`(`.github/workflows/install-check.yml`),在 GitHub 的一台 Mac、一台 Windows,以及 x86_64 與 Arm 的 Ubuntu 24.04 各一台上，都沒裝過 Fjotur:照 README 的那一行安裝、用最小的模型建池子(Mac 在網頁上建,Windows 與 Linux 用 `fjotur pool create`)、從入口問一句，再 `fjotur uninstall --purge --yes`。大約 10 分鐘;失敗會寄信給主人。也可以對任何一版手動跑(Actions → install-check → Run workflow,填 tag)。它看不到的：瀏覽器有沒有真的打開、機器為主人讓出、NVIDIA 顯示卡。

brunna 的使用方用 `brunna service add` 安裝時,會採用發布滿三天的最新 tag;這個專案自己的 session 不看 tag,跟 main 的 HEAD。

## 只有主人能做的發布設定(GitHub,第一次公開之前)

release 的工作在 GitHub 上要等主人按核准才跑(`environment: release`),Actions 用 commit 雜湊釘住。下面三件是 repo 的設定，不在程式碼裡，
要在 GitHub 上設(網頁，或用有 repo admin 權限的 gh API;v1.5.0 時是後者)。核准擋得住誤推的 tag,擋不住拿著主人 gh 登入的人
(他一樣能用 API 核准);只有主人能做的是簽章(上面 6)。三件設定:

1. **release 環境要人核准**:repo 的 Settings → Environments → New environment,名字填 `release`。勾 Required reviewers,把自己加進去;
   Deployment branches and tags 選 Selected,加一條 tag 規則 `v*`。之後推 tag 時，工作會停在「等核准」,主人在 Actions 頁按 Approve
   才會發。
2. **保護 `v*` tag**:Settings → Rules → Rulesets → New tag ruleset,目標填 `v*`,勾 Restrict updates 和 Restrict deletions。發出去的
   tag 就不能被移動或刪掉(上面第 4 點，現在由 GitHub 擋)。
3. **保護 main**:同一頁再建一個 branch ruleset,目標選預設分支，勾 Restrict deletions 和 Block force pushes。

做完之後推一個測試用的 tag,確認工作會停在等核准;確認完把那個 tag 留著不發(拒絕核准即可)。

## 各版

公開之前的版本(v1.0.0 到 v1.4.0)只在維護者自己的機器上用過，這裡從第一個公開的版本開始寫。

### 待發

- 網頁上每個模型都有上下文長度的選單(8K 到 128K),每個長度會說能同時留住幾段對話,或還差多少記憶體;API 畫面會顯示現在用的長度。
- 選的長度超過模型檔能讀的位置時,會說模型檔最多能讀多少,不再說成記憶體不夠。(真機驗過)
- 為 Qwen3.8-27B 建的池子，一個請求可以用 8,192 個位置(原本 2,048),留空間給它思考。
- Qwen4-35B-A3B 的模型檔最多能讀 131,072 個位置(原本 8,192),所以上下文長度選單能選到 128K。8,192 個位置以內，算出來的跟舊檔完全一樣;八段對話跟原廠模型比，最後回答的位置有 89.5% 選了同一個字。(真機驗過)
- 請求長到沒有一台機器放得下時,每種 API 格式和聊天頁都會說清楚,並說讀到哪裡,請使用者開新的對話。
- 模型還在載入時,串流會先開始,並回報載入到哪裡;模型閒置 15 分鐘才放掉(原本是 5 分鐘)。(真機驗過)
- 一直放不下的工作,幾分鐘內就會說,不再反覆讀一個小時。(真機驗過)
- Linux 機器可以加入池子：主機會清點處理器、記憶體、NVIDIA 顯示卡和處理器分區,`fjotur install` 會把它裝成使用者自己的 systemd 服務，開機就跑，沒人登入也一樣。沒有螢幕的伺服器一律出借。搭配 CUDA 13 版的 PyTorch 時,Linux 上的顯示卡又能用位元組乘法了。(真機驗過)
- 在 Linux 上，沒有登入過的使用者(用 `su` 切過去的，或剛開機的機器)也能用 `fjotur install`:它會開 linger,等使用者自己的 systemd 起來;系統兩樣都不允許時，什麼都不裝，並說出管理員要跑的那一行。(真機驗過)
- 放不下半個模型來量速度的機器(例如卡借出的量少於大模型的一半),改用 12 層來量，不再被拒於池子外;`--probe` 一樣可以指定層數。(真機驗過)
- 讀過前幾層後要依 token 查表的模型(Qwen4),只借卡時會說第一段要放在處理器上，不再說成哪裡都放不下。
- 在池子的主控機上，只要池子裡沒有別台機器能跑這個模型，主人用鍵盤滑鼠時它的裝置就不讓路:只有一台機器、在自己網頁上建的池子，第一個問題馬上就有答案。按暫停、全螢幕、用電池時照樣讓路。(真機驗過)
- 主機在 Windows 上又能啟動了：自從加上 Linux 桌面的輸入偵測，它一啟動就會停，因為去查 Windows 沒有的使用者編號。(真機驗過)
- 裝置重新啟動時，前台如果有一次連不到會合點，不會再從此停止查看裝置(之前它還會回應，但再也沒有裝置加入或離開，請求一直等)。查看失敗的那一輪會把失敗的位置寫進 log,下一輪照常進行。(真機驗過)
- 排層時，顯示卡的空間會照請求最長可能的長度來算：放得下層、但做不出長提示需要的那一趟的卡，不會再被排進去(以前要等到真的讀到那麼長的提示才失敗)。
- 因為機器要回記憶體而被停掉的指令工作，會依序等 5、10、20 分鐘才重跑;第四次被停就以 `memory` 失敗，並寫出每次它用了多少，不會再每分鐘重跑一次。
- 池子預設會留住答完的對話，下一輪就不用重讀前面讀過的：放得下幾段就留幾段，最多 4 段，不會因此少放一層或少一個座位;`pool.json` 會寫留了幾段(`kept`),以及為什麼沒留更多(`kept_why`)。以前只有用 `--keep` 啟動的池子會留，可是主機從來沒帶這個參數。網頁的模型頁會顯示記住幾段對話，上下文選單的每個長度也會寫選了能記住幾段。(真機驗過)
- 模型還沒排好時有裝置加入，剛好又有請求進來或結束，前台不再整個卡住(之前請求會一直等，也不會再接回任何裝置)。
- 用 MLX 出借的機器(Mac 上原廠的浮點模型)可以跑 Qwen3.5 的模型,工具呼叫也跟整數引擎一樣照語法寫,所以可以要求它一定要呼叫工具(`tool_choice` 設 `required`,或指定函式)。(真機驗過)
- 在 Linux 桌機上，機器會像在 Mac 和 Windows 上一樣讓給主人：鍵盤或滑鼠在用的時候(GNOME 的 Wayland 和 X11,KDE 的 X11)、有東西佔滿螢幕的時候(X11),以及用電池的時候。看不出來的情況，跟以前一樣一律出借。(在虛擬機上驗過)
- x86 處理器上,照區塊存的權重(GGUF 的 3 到 8 位元那幾種)在一次 16 個位置以上的呼叫裡加總快 1.5 到 1.9 倍,2 個位置起就比較快,所以在那裡讀提示比較快(35B 模型的前 23 層在 i7-12700K 上:1.36 倍);每個結果逐位元相同。(真機驗過)
- NVIDIA 顯示卡上,照區塊存的權重在一趟裡最多 16 個位置共用讀一次,不再每個位置各讀一次,所以在那裡讀提示比較快(27B 模型的前 20 層在 RTX 4070 Ti 上:4,064 個 token 26 秒,原本 45 秒);每一個結果逐位元相同。
- 前台如果還在回答，卻不再看有哪些裝置在，主機會在兩分鐘內把它重啟，就跟前台不再回答時一樣。
- 在 Windows 上，從 wheel 安裝、不是正式版的 Fjotur,`fjotur uninstall --purge` 現在也會整個移除，連指令一起，不會再留下 `fjotur.exe`。(在 GitHub 的 Windows 機器上驗過)
- 池子主控機上的程式可以用自己的權杖替好幾個人交批次(`secrets/batches-token.json`,每次啟動都換一把):它只開得了批次和計畫，用程式給的名字分開，也不能刪除;`GET /api/models` 不用權杖，列出池子在服務的模型和各自有沒有載入。跟批次有關的每個回應(匯出也是)都會帶程式能依靠的合約版本(`X-Fjotur-Batch-API`)。(真機驗過)
- 批次的每個結果都會記下算它花了多少(讀和寫的 token 數、秒數),批次的進度帶整批的加總。(真機驗過)
- 計畫會記下它跑的是哪一份權重：同一個模型名稱底下的檔案換了，就不再沿用試跑的結果。
- 每一批的用量只算它自己算過的，不管最後哪個答案算數，所以部分重做過的批次，會保留它自己那幾次的用量。
- 因為模型放不下而在等的批次，會說怎樣才放得下(哪個單位要再借出多少，或要一台還沒加入的機器帶來多少)。
- 做完但有欄位沒找到的份，可以換個說法重做;照原樣重做會被拒絕，因為同一個說法會得到一樣的答案。同一份的幾個答案裡，找到最多欄位的那個算數(一樣多時用新的),所以重做永遠不會把找到的東西弄丟，每一份也會說它用的是第幾個答案。

### v1.8.0(2026-12-15)

只升次版號:加了一個選項和一個 API(前台的 `--context-of WEIGHTS=TOKENS`;網頁的 `PUT /api/context`;池子狀態裡每個模型的 `context` 與 `contexts`),沒有拿掉或改變現有的,`interface` 還是 1。給使用者看的變化:

- 模型清單加入 Qwen3.5-4B。建立池子的那台機器借得出 7 GiB 以上時，新池子預設用它;借不到的照樣從 Qwen2.5-1.5B 開始。看的是建立當下借得出多少，不是機器有多少記憶體。`fjotur pool create` 不帶 `--model` 時會說選了哪個、為什麼。
- 每個模型可以有自己的上下文長度:`PUT /api/context` 在執行中的池子上設成 2K 到 128K 其中一個，不用重開、也不重新載入，放不下的會拒絕。池子狀態會列出每個模型現在的長度，以及 8K 到 128K 各自在這裡的機器上放不放得下。
- 修正:Windows 上 `fjotur uninstall --purge` 結束後一會兒，也會把 fjotur 指令和它的 Python 刪掉，結束碼是 0;新建的池子不再因為單元重新載入模型，讓最早的幾個問題失敗;不是主控的機器上,API 畫面會說要到哪一台開。

### v1.7.0(2026-12-15)

只升次版號:加了指令、選項與 MCP 工具(`fjotur jobs run`、`room`、`format`、`hash`、不帶 key 的 `status`;
`fjotur run --canary`、`--effects external`、`--follow`;工具 `job_room`、`job_format`、`hash_path`;網頁的 `/api/jobs`;`--busy-after`),沒有拿掉或改變現有的,
`interface` 還是 1。給使用者看的變化:

- 指令工作:`fjotur jobs run` 直接把這個資料夾和一個指令交出去，不用寫工作檔;`fjotur jobs status` 不帶 key 會列出這台正在跑與排隊中的工作;`fjotur jobs room` 說出指令工作在這台現在、平常與最多能用多少記憶體。
- 用 `replaces` 重交的工作會頂替排隊中那個的位置;超過自己要的記憶體的工作會繼續跑但收到警告，記憶體不夠時最先被停;被要求停下的工作有時間收尾，重試時找得到它的 checkpoint 資料夾。
- `fjotur run --canary` 先跑一項，照它實際用的量安排其餘的;`--follow` 即時顯示正在跑的工作寫出的東西。資料夾輸入每台機器只解開一次，給它的工作共用。
- 網頁改版:側邊的畫面列、總覽上把執行中模型的每一層從頭排到尾、回答一邊寫一邊顯示速度，並有深色模式。網頁會顯示機器正在跑指令工作，以及用了多少、還有幾個在等;手機與摺疊機的版面;中文與日文改用全形標點。
- 池子忙到聊天或寫程式工具的請求短時間內排不到位子時(`--busy-after`,預設 120 秒),會回答「忙碌」並說何時再試(`Retry-After`),不讓它一直等;批次工作照樣等。串流的每一段都會說到目前寫了幾個 token。
- 跟其他工作並排時，很長的提示詞分段讀，不再卡住其他工作。
- 修正:Windows 上網頁與 LLM 入口各用自己的埠，移除服務時會結束它啟動的每個程式;單元在自己機器上重開後立刻拿回名字;回答在模型檔案列出的每個結束符號停下;重新整理時 API 畫面完整顯示。
- 每份公開的文件都有英文與繁體中文。

### v1.6.0(2026-12-13)

只升次版號:加了指令與選項(`fjotur uninstall --purge`、`fjotur connect codex`、`/v1/responses`、網頁建池子的
`/api/setup`),沒有拿掉或改變現有的,`interface` 還是 1。給使用者看的變化:

- 安裝程式最後讓 Fjotur 一直開著，並在瀏覽器打開本機網頁;還沒有池子的機器，在網頁上選模型、留多少記憶體給自己，就能建池子。其他機器還是用 `fjotur join` 加入。
- `fjotur uninstall --purge` 把 Fjotur 整個拿掉，先列出每一項與大小再問。
- OpenAI 的 Responses 格式(`/v1/responses`)與 `fjotur connect codex`;OpenCode 在小的上下文視窗也能用。
- 修正:建池子時埠被別的程式佔住會說明;主機沒在跑時建池子會把它裝上;讓出時的狀態不再像出錯;盤點失敗或不完整時主機不再停掉;改名立刻出現在每台的頁面。

### v1.5.0(第一個公開的版本,2026-12-13)

第一個公開的版本接在 v1.4.0 後面，只升次版號:brunna 服務的介面沒變(`interface` 還是 1)。拿掉舊名的環境變數、
設定資料夾與服務名稱也不算改介面，因為那些只是維護者自己三台機器搬家用的，公開版的使用者從來沒裝過。

這一版能做的事寫在 README 的「Status」,發的時候 tag 的說明(也就是 GitHub release 的說明)用英文照那一段寫給使用者看，
再附上 Windows 與 Mac 從安裝到第一個回答各要多久(`docs/launch.md` 有量到的時間)。
