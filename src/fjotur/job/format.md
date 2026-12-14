## 一份工作

```yaml
v: 1                          # 這份契約的版本
kind: command                 # chat | command
key: vc-2026-11-29-exp7-p013  # 呼叫的人自己給的編號:同一個 key 再交一次,拿回的是同一份工作,不會做兩次
group: vc-exp7                # 同一組的工作一定用同一個環境、同一種引擎跑完(見「不准偷偷換」)
batch: vc-exp7-scores         # 一起交的:一起看(status 可以用它查)。只管交付,不鎖執行條件;一批可以沒有 group,也可以整批同一個 group
after: [vc-2026-11-29-exp7-split]   # 這幾份做完才開始(合併分塊結果時用)
class: batch                  # batch | interactive;command 只能是 batch
deadline: 2026-11-30T09:00+08:00    # 可以不給;給了而做不到,會在排隊時就回「做不到」,不會做到一半才放棄
```

### 不准偷偷換

這是研究專案最在意的一條,也是這個系統本來的原則:

- 呼叫的人指定的條件(要哪種引擎、要不要顯示卡、哪個環境)**做不到就失敗,並說原因**,不會換成別的做法。
- 同一個 `group` 裡的工作,第一份用了什麼(哪種引擎、哪一版環境、哪一類裝置),其餘的就照那個。後面的工作找不到符合的裝置時,
  等著或失敗,不會換。
  第一份還沒定下條件之前(已經開始、還沒建好環境),同一組的其他份先等,不會在別台同時開始、各自變成「第一份」。
- 實際用了什麼,一律寫在紀錄裡(見「拿回的紀錄」)。

### 沒有副作用

跟單位契約一樣:一份工作是「輸入進去、輸出出來」。`command` 的指令只能寫它自己的工作資料夾。這是「同一份工作做兩次、丟掉一份」
能成立的前提,系統靠這個在裝置離開時重做,也靠這個抽查(兩台做出來的輸出雜湊應該相同)。

## `command` 的欄位

```yaml
environment:
  python: "3.12"
  pyproject: {path: /…/research-project/pyproject.toml, sha256: 9a…}   # uv 要 pyproject.toml 與 uv.lock 兩個才建得出環境
  lock: {path: /…/research-project/uv.lock, sha256: 3f…}   # 兩個都跟輸入一樣給(url、path 或 from);同一組雜湊只建一次、留著重用
  project: in/code/research-project   # 可以不給:專案本身在哪(某個 unpack 的輸入裡);給了就另外裝一層(見下)
workdir: in/code/research-project/experiments/e1b   # 可以不給:指令在哪裡跑(某個 unpack 的輸入或資料夾輸入裡);不給就是工作資料夾
command: [python, -m, cell_eval, score,             # 一個參數一格,不經過 shell
          --pred, "{in:pred}", --real, "{in:real}", --out, "{out:scores}"]
inputs:
  real: {url: https://…/K562.h5ad, sha256: c0…, bytes: 10600000000}   # 公開的資料:裝置自己下載
  pred: {from: vc-exp7-train, output: predictions}                    # 池子裡另一份工作的輸出:留在裝置上,不經過呼叫的人
  code: {path: /…/research-project/handoff/exp7/code.tar, sha256: 5e…}    # 同一台機器上呼叫的人的檔案:給位置,不搬
outputs:
  predictions: {max_bytes: 400000000}               # 留在池子裡給下一份工作用的,可以很大
  scores: {directory: true, max_bytes: 16000000, return: true}   # 要拿回去的:最多 16 MB(見下)
resources:
  threads: 8                                        # 剛好這麼多;算進引擎的身分(見下)
  memory_gib: 40
  disk_gib: 20
  gpu: none                                         # none | cuda
  max_minutes: 120
  stop_grace_s: 60                                  # 可以不給:要停時先送 SIGTERM,給這麼多秒收尾再強制結束(1–300,預設 60)
requires:                                           # 指定的條件:做不到就失敗(見上)
  platform: macos-arm64                             # macos-arm64 | windows-x86_64 | linux-x86_64 …;也可以是一串
                                                    # [macos-arm64, linux-x86_64]:哪一台有空就去哪一台(結果可能因平台不同而不同)
  engine: cpu                                       # 呼叫的人自己的名字,例:cell-eval2 的 cpu 或 gpudge
seed: 42
deterministic: same-engine                          # same-engine | across-devices | no
notify: info                                        # 做完寄信的種類:info(預設)| request | none
```

- `{in:名字}`、`{out:名字}` 在裝置上換成**相對於指令執行位置**的路徑,所以程式寫進輸出裡的路徑在哪台跑都一樣(研究專案 2026-11-30 的回饋);寫了工作沒有的名字就拒收。沒給 `workdir` 時指令在工作資料夾裡跑,路徑就是 `in/名字`、`out/名字`;給了 `workdir` 時,指令在那個資料夾裡跑(腳本裡寫的相對路徑,例如 `open("config.yaml")`,照樣找得到),佔位符換成從那裡出發的路徑,例如 `../../../../out/名字`。`workdir` 必須是 `in/<某個 unpack 的輸入或以 path 給的資料夾>/…`,不能有 `..`;程式碼可以直接用資料夾輸入給，不必包成 tar(2026-12-14 起)。輸入加 `unpack: true` 時是一個 tar 檔,解開成一個資料夾給指令(放程式碼用)。
- **輸入可以保留原檔名**(2026-12-05 起):輸入加 `file_name: s1.h5ad`,檔案就放在 `in/名字/s1.h5ad`,`{in:名字}` 換成那個檔案的路徑(很多科學資料靠副檔名讀)。`file_name` 只能是一個檔名(不含資料夾、不以 `.` 開頭),不能跟 `unpack` 一起用。沒給的輸入照舊是 `in/名字`。
- **環境分兩層**(2026-12-05 起):共用的那一層照 `python`、`pyproject.toml`、`uv.lock` 的雜湊建一次、留著重用,用 `uv sync --frozen --no-install-project`,不裝專案本身(只照 lock 快取的環境裝了專案,改了程式、lock 沒變時會跑到舊的那份)。給了 `environment.project` 時,再依「共用那一層 + 程式碼的雜湊 + 專案位置」建一層薄的:用 `.pth` 看得到共用那層的套件,再用 `uv pip install --no-deps` 把專案裝進去(不是 editable)。`src/` 結構的專案匯入得到,`[project.scripts]` 的指令也在 `PATH` 上(薄的那層在前)。同一台、同一份程式碼只裝一次;紀錄裡的套件清單是兩層合起來的。
- **輸入有三種來源**:
  - **公開網址 + 雜湊**:裝置自己下載,下載完比對雜湊,不符就失敗;同一個雜湊只下載一次、留在裝置上。
  - **池子裡另一份工作的輸出**(`from` 指那份工作的 `key`):那份工作必須是同一個呼叫的人交的、已經完成。輸出以雜湊存在池子裡,
    需要時才在裝置之間搬,不回到呼叫的人那裡。所以一條流程裡的中間產物(例如數百 MB 的預測檔)不用傳來傳去。
  - **同一台機器上呼叫的人的檔案**(`path` + `sha256`;例如它自己的程式碼、切分設定、它算出來的中間檔)。依據是 brunna
    2026-11-30 的回覆(維護者的方向「同一台機器上不搬檔案,直接給位置」):兩個專案都沒開沙盒,彼此的資料夾本來就讀得到。
    規矩:呼叫的人把檔案寫在**它自己的**資料夾,寫完再改名放到那個路徑(我們不會讀到寫一半的);我們讀之前先驗 sha256,不符就
    `input_mismatch` 拒收;我們**不寫進對方的資料夾**。
    `path` 也可以是**一個資料夾**(2026-12-13 起):不用打包，就地讀。開始前先用 copy-on-write clone(APFS 的 `cp -c`)複製一份給指令，
    指令改到的只有那份，原本的資料夾不會被動到;再對複製出來的那份驗雜湊。資料夾的 `sha256` 這樣算：每個檔案一行
    `相對路徑\0那個檔案的 sha256\n`(路徑用 `/`,依路徑排序;空資料夾不算),再對整段算 sha256。不用自己算:`python -m fjotur.job hash <路徑>`
    或 MCP 工具 `hash_path` 會給 `sha256` 與 `bytes`,加 `--files`(MCP 是 `files: true`)再列出每個檔案的 sha256,方便自己核對。
    有資料夾輸入的工作**只在資料夾所在的那台跑**,不會被放到別台;`requires.platform` 要的不是這台的平台，交件時就拒收。
    每份工作開始前都會先 clone、再重算一次雜湊。在 mini(M4 Pro,14 核)上量 5 GB 的資料夾，量的時候負載約 5,有一份別的工作在跑:50 個 100 MB 的檔案,clone 0.01 秒、雜湊 2.1–2.3 秒;20,000 個 256 KB 的檔案,clone 2.1 秒、雜湊第一次 7.3 秒、第二次 2.9 秒(2026-12-13)。所以 5 GB 的輸入，開始前大約多等 3 到 10 秒。
    單一檔案的 `path` 輸入，工作被放到別台機器時由我們自己搬過去(打包送去、到了再驗雜湊)。哪一方開了沙盒以後怎麼辦,brunna 有草稿
    (它的 docs/design/shared-data.md:產出方宣告讀者、讀取方由維護者准),到時再照著做。
- **拿回的輸出**:
  - 小的(`return: true` 的那幾個加起來最多 16 MB)直接經 `job_result` 回,因為 MCP 工具與 `brunna service run` 都只帶得回這麼多。
  - 大的寫在**我們自己的**資料夾 工作資料夾裡的 `jobs/<呼叫的人>/<工作的 key>/out/`(寫完再改名),做完的信裡帶每個輸出的路徑與 sha256;呼叫的人要留
    就自己複製一份。同一台機器上這樣就交得回去;也都可以當下一份工作的輸入。
- **執行緒數是 `command` 工作引擎身分的一部分**(呼叫的人自己的程式;這個系統的整數引擎不是:它的結果跟執行緒數無關,測試用 1 與 3 個執行緒比對逐位元相同,雜湊只由模型檔決定)。研究專案量過:GEARS 用 8 與 14 個執行緒,訓練結果不同;同一個數重跑相同。所以
  `threads` 是「剛好這麼多」,不是上限;裝置上同時設好 `OMP_NUM_THREADS` 這一類變數,並記進紀錄。
- **`deterministic` 有三級**:
  - `same-engine`:同一種裝置、同一個引擎身分(平台、處理器型號、執行緒數、環境、顯示卡與驅動)才相同。抽查只在身分相同的兩台之間做。
  - `across-devices`:任何裝置都相同(例如 cell-eval 的評分,研究專案預期如此但還沒驗證,可以當第一個抽查實例)。
  - `no`:不保證。不抽查,裝置離開時重做的結果也可能不同,紀錄會寫明是哪一次的輸出。
- `notify` 預設是 `info`:做完時寄一封 info 給交件的專案,對方下一個 session 開場會看到。要對方「收到就動手」才用
  `request`,而且只在交件的人自己要求時。
- **切塊交給呼叫的人**:cell-eval2 本來就有「分割評分、最後合併」,呼叫的人交 N 份分塊的工作,加一份 `after` 指著它們的合併工作。
  系統不去猜指令怎麼切。

## `chat` 的欄位

```yaml
model: Qwen/Qwen2.5-14B-Instruct
messages: [{role: user, content: "…"}]
max_tokens: 512
temperature: 0           # 整數引擎目前只收 0
equivalence: distribution   # distribution | quality(單位契約的兩級等價)
```

跟現在的 HTTP 入口收的一樣,只是多了共用的欄位(`key`、`group`、`class` 等),而且可以交了就走、之後再拿。

## 狀態

```
已收 → 排隊 → 執行中(在哪台) → 完成 | 失敗 | 已取消
```

失敗一定帶一個原因,從固定的幾種裡選,外加一段說明:

| 原因 | 意思 |
| --- | --- |
| `cannot_meet` | 沒有裝置符合 `requires` 或 `resources`,或趕不上 `deadline` |
| `input_mismatch` | 下載的輸入跟雜湊不符,或下載不到 |
| `environment` | 照 `uv.lock` 建不出環境 |
| `exit` | 指令以非 0 結束 |
| `timeout` | 超過 `max_minutes` |
| `memory` | 超過 `memory_gib`,而這台要回記憶體時被停掉 |
| `output_too_large` | 輸出超過 `max_bytes` |
| `device_lost` | 裝置中途離開,而且重做也失敗了(會先自動重做) |
| `refused` | 這個呼叫的人不能交這種工作 |
| `runner` | 我們這邊出了錯(指令還沒開始或跟指令無關),說明裡有錯誤;不是工作本身的問題,可以再交一次(換一個 key) |

### 失敗後怎麼重交

`key` 認的是整份內容(整個 JSON,包括 `resources`)。同一個 `key`、內容一個字都沒改，再交一次不會重做，回的是原本那份工作現在的狀態;已經失敗的，回的還是那筆失敗。
內容改了(例如把 `memory_gib` 調高)又沿用同一個 `key`,會被拒收:`was handed in before with other content: a new job needs a new key`。要改還在排隊的工作(例如調高記憶體),用新的 `key` 重交，並寫 `replaces: <舊 key>`(2026-12-14 起):舊的會以 `cancelled`(原因 `replaced`,`replaced_by` 寫新的 key)結束，新的接手它在隊伍裡的位置。舊的如果已經在跑或已經結束，就會拒收並說明;在跑的要先取消或等它跑完。
所以失敗後要重做，一律換一個新的 `key`(例如加 `-b`、`-c`)。不是工作本身的錯而被中斷的(機器掉線、主人拿回、記憶體被別的程式佔走、
runner 重開),服務會用同一個 `key` 自己再試，不用重交;runner 被停下的那次 attempt 有 `why`,寫是誰、為什麼停的(例如部署新版而重開);部署新版期間不會開始新的工作：排隊的工作照樣寫出自己真正在等什麼，只有本來就能開始的那份會寫「would start now, but …」,並寫出最晚到幾點;因為主人要回記憶體(memory)而停下的 attempt,`why` 會寫原因，以及當時最忙的幾個程式(名稱、pid、CPU、記憶體);紀錄的 `attempts` 會多一筆，等待訊息也會說上一次做到一半被停下。工作在跑的時候,`status` 的 `log` 是這次 attempt 從開頭(`--- attempt N …` 那行)到現在的輸出。

**停下的時候先問、再收尾(2026-12-14 起)。** 要停一份在跑的工作時，先對它整個行程群組送 SIGTERM,給 `resources.stop_grace_s` 秒(預設 60,最多 300)自己結束，時間到了才送 SIGKILL。有兩種情況給的時間比較短：主人要回記憶體時最多 20 秒(主機等記憶體回來只等 30 秒),服務本身重啟時最多 8 秒(系統只給主機 20 秒停下)。指令的環境變數 `FJOTUR_CHECKPOINT` 是一個資料夾，同一份工作的每次 attempt 都是同一個：收到 SIGTERM 時把能接著做的東西寫進去，下次 attempt 開始時先看裡面有沒有東西。工作結束(done、failed、cancelled)後就刪掉。這個資料夾只在收件的那台機器上;派到別台 program 單位跑的工作沒有這一項。已經在跑的工作，不會因為服務要開新工作而被停，也不再因為機器忙(負載高)而被停，只會跑得慢一點;會停的只有：取消、超過時間、服務重啟、主人拿回機器、主機要回記憶體。

### 記憶體怎麼量

`resources.memory_gib` 是申請的量：跑的時候大約每秒量一次。量到的超過它時，工作不會馬上停(2026-12-14 起;以前是馬上以 `memory` 失敗):狀態多一項 `warning`,log 寫一行警告，工作繼續跑;但這台要回記憶體時，它是第一個被停的，而且會以 `memory` 失敗、不自動重試(用同樣的量重試只會再被停),要調高 `memory_gib` 重交。量的是**整個程序群組**
(指令和它開的所有子程序)加起來:

- **Mac**:每個程序的 `phys_footprint` 加總(活動監視器顯示的「記憶體」),包括被壓縮與放到 swap 的頁。所以會比
  `/usr/bin/time -l` 的 maximum resident set size 大;那只是一個程序、而且不算壓縮掉的部分(曾經量到 17.6 對 18.5 GiB)。
- **Linux**:每個程序的 RSS 加總(`ps -o rss`)。幾個程序共用的頁會各算一次，多程序共用大陣列時會算得比實際多。
- **Windows**:指令在 WSL 裡跑，照 Linux 的量法。
- 結束時另外拿系統記下的單一程序最高 RSS(`ru_maxrss`)比一次，取大的;太短、來不及量的指令也有數字。

事先量：在同一種機器上跑一份縮小版或一整份，量整個程序群組的最高值。Mac 上最接近的是在活動監視器看「記憶體」欄,
或用 `footprint -p <pid>`(子程序要一起加);Linux 上用 `/usr/bin/time -v` 的 Maximum resident set size(只算一個程序,
有子程序時要加總)。交件時至少多留 **20%**,而且不少於 **2 GiB**;資料量會隨輸入變大的，照最大的那份輸入量。
每一次 `attempts` 都有自己的 `peak_memory_gib`(量到的最高值),以及 `memory`:每 30 秒一點的 `[開始後的秒數, 這 30 秒裡最高的 GiB]`,看得出記憶體在什麼時候長上去(2026-12-13 起;之前的紀錄沒有)。整份紀錄上的 `peak_memory_gib` 是最後一次的。下一批可以照它調。

## 拿回的紀錄

每一份工作都有一筆,做了幾次就列幾次(重做、抽查都算):

| 欄位 | 內容 |
| --- | --- |
| `job` | 系統的編號,加呼叫的人給的 `key` 與 `group` |
| `attempts[]` | 每一次:在哪台裝置、開始與結束(那台裝置的時鐘)、結束狀態、離開碼 |
| `engine` | 實際用的引擎與版本;`command` 是平台、處理器型號、執行緒數與相關的環境變數(`OMP_NUM_THREADS` 等)、建出來的環境裡每個套件的版本、Python 版本、有顯示卡時的型號與驅動與 CUDA 版本;`chat` 是哪個引擎、哪些裝置、數值規格 |
| `command` | 代入路徑之後實際執行的指令 |
| `inputs` | 每個輸入比對過的雜湊 |
| `outputs` | 每個輸出的雜湊與大小;小的直接附上 |
| `log` | 指令的標準輸出與錯誤的最後一段;完整的另外拿 |
| `checked` | 抽查過的話:另一台做出來的雜湊相同與否 |
