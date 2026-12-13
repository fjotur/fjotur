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
workdir: in/code/research-project/experiments/e1b   # 可以不給:指令在哪裡跑(某個 unpack 的輸入裡);不給就是工作資料夾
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
requires:                                           # 指定的條件:做不到就失敗(見上)
  platform: macos-arm64                             # macos-arm64 | windows-x86_64 | linux-x86_64 …;也可以是一串
                                                    # [macos-arm64, linux-x86_64]:哪一台有空就去哪一台(結果可能因平台不同而不同)
  engine: cpu                                       # 呼叫的人自己的名字,例:cell-eval2 的 cpu 或 gpudge
seed: 42
deterministic: same-engine                          # same-engine | across-devices | no
notify: info                                        # 做完寄信的種類:info(預設)| request | none
```

- `{in:名字}`、`{out:名字}` 在裝置上換成**相對於指令執行位置**的路徑,所以程式寫進輸出裡的路徑在哪台跑都一樣(研究專案 2026-11-30 的回饋);寫了工作沒有的名字就拒收。沒給 `workdir` 時指令在工作資料夾裡跑,路徑就是 `in/名字`、`out/名字`(跟以前一樣);給了 `workdir` 時,指令在那個資料夾裡跑(腳本裡寫的相對路徑,例如 `open("config.yaml")`,照樣找得到),佔位符換成從那裡出發的路徑,例如 `../../../../out/名字`。`workdir` 必須是 `in/<某個 unpack 的輸入>/…`,不能有 `..`。輸入加 `unpack: true` 時是一個 tar 檔,解開成一個資料夾給指令(放程式碼用)。
- **輸入可以保留原檔名**(2026-12-05 起):輸入加 `file_name: s1.h5ad`,檔案就放在 `in/名字/s1.h5ad`,`{in:名字}` 換成那個檔案的路徑(很多科學資料靠副檔名讀)。`file_name` 只能是一個檔名(不含資料夾、不以 `.` 開頭),不能跟 `unpack` 一起用。沒給的輸入照舊是 `in/名字`。
- **環境分兩層**(2026-12-05 起):共用的那一層照 `python`、`pyproject.toml`、`uv.lock` 的雜湊建一次、留著重用,用 `uv sync --frozen --no-install-project`,不裝專案本身(只照 lock 快取的環境裝了專案,改了程式、lock 沒變時會跑到舊的那份)。給了 `environment.project` 時,再依「共用那一層 + 程式碼的雜湊 + 專案位置」建一層薄的:用 `.pth` 看得到共用那層的套件,再用 `uv pip install --no-deps` 把專案裝進去(不是 editable)。`src/` 結構的專案匯入得到,`[project.scripts]` 的指令也在 `PATH` 上(薄的那層在前)。同一台、同一份程式碼只裝一次;紀錄裡的套件清單是兩層合起來的。
- **輸入有三種來源**:
  - **公開網址 + 雜湊**:裝置自己下載,下載完比對雜湊,不符就失敗;同一個雜湊只下載一次、留在裝置上。
  - **池子裡另一份工作的輸出**(`from` 指那份工作的 `key`):那份工作必須是同一個呼叫的人交的、已經完成。輸出以雜湊存在池子裡,
    需要時才在裝置之間搬,不回到呼叫的人那裡。所以一條流程裡的中間產物(例如數百 MB 的預測檔)不用傳來傳去。
  - **同一台機器上呼叫的人的檔案**(`path` + `sha256`;例如它自己的程式碼、切分設定、它算出來的中間檔)。依據是 brunna
    2026-11-30 的回覆(維護者的方向「同一台機器上不搬檔案,直接給位置」):兩個專案都沒開沙盒,彼此的資料夾本來就讀得到。
    規矩:呼叫的人把檔案寫在**它自己的**資料夾,寫完再改名放到那個路徑(我們不會讀到寫一半的);我們讀之前先驗 sha256,不符就
    `input_mismatch` 拒收;我們**不寫進對方的資料夾**。這只在工作跑在同一台機器上時成立:工作被放到別台機器時,檔案由我們自己搬過去
    (照雜湊、搬完再驗),這一段還沒做;做之前這種輸入的工作只放在呼叫的人那台機器上。哪一方開了沙盒以後怎麼辦,brunna 有草稿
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
| `memory` | 超過 `memory_gib` 被停掉 |
| `output_too_large` | 輸出超過 `max_bytes` |
| `device_lost` | 裝置中途離開,而且重做也失敗了(會先自動重做) |
| `refused` | 這個呼叫的人不能交這種工作 |
| `runner` | 我們這邊出了錯(指令還沒開始或跟指令無關),說明裡有錯誤;不是工作本身的問題,可以再交一次(換一個 key) |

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
