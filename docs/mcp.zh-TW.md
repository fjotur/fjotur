[English](mcp.md)

# 給 agent 用的 MCP 介面

最後更新:2026-12-23。狀態:已實作;這份照實際做出來的樣子寫。參考了 The Crucible 用過、後悔過的做法。

讓 Claude Code 這類 agent 直接「問運算池裡的模型」和「看運算池的狀態」。網頁、`fjotur` 指令與這裡是同一件事的三個入口:每個工具對到網頁上的一個動作與一個 `fjotur` 指令,三者呼叫同一層程式,不各寫一份。

## 原則

- **一個使用者會做的事,就是一個工具**,名稱是「動詞_名詞」。相近的做法用參數分,不拆成好幾個工具。
- **同一種東西永遠同一個形狀。** `ask_model` 的回答與 `job_result` 拿回來的回答一模一樣;任何工具給的 `job_id`,其他工具都能用。
- **工具說明先寫回傳什麼,再寫參數。** 同步工具的說明寫明「要同時問好幾題,用 `start_job`」。
- **第一版只讀與問。** 不改任何設定;改動以後要開,也要主人在設定檔裡打開,預設關。
- **永遠不做的工具:** 讀或換 API 金鑰、產生邀請碼。兩者都是憑證,一給 agent 就進了模型的上下文。
- **身分由環境決定,不是參數。** brunna 啟動它時帶 `--caller-from brunna`,呼叫者就是 `BRUNNA_CALLER` 裡的名字,沒有這個名字就全部拒絕;不帶這個旗標啟動,就是這台的主人自己接的,照常服務。`clientInfo` 的名字只記進紀錄。每次呼叫都記下呼叫者;工具沒有「我是誰」的參數。
- **只跟這台的主機說話。** MCP 伺服器跑在 agent 那台,走 stdio,只連這台主機的本機介面,跟網頁同一條路;它不拿前台的金鑰。本機介面的權杖與埠號由主機每次啟動時寫在設定檔旁的 `secrets/page-token.json`(`token` 與 `port`,權限 600),MCP 每次呼叫都重讀,權杖不進 agent 的上下文。stdout 只放協定,日誌一律寫 stderr。找主機的方式:經 brunna 時讀 workspace 裡不進版控的 `mcp.local.toml`;使用者自己接時跟 `fjotur` 同一套(`--settings`、`FJOTUR_SETTINGS`、`fjotur install` 記下的位置)。
- **回答一律是文字(JSON)。** brunna 轉送時只傳文字與圖片,也不傳工具的 annotations,所以「只讀」寫在工具說明裡。伺服器 20 秒內要回 `initialize` 與 `tools/list`。
- **看得到什麼跟網頁一樣由角色決定。** `supplier` 的機器上,`get_pool` 與 `ask_model` 都回 `not_allowed`。

## 工具

### `get_pool`:看運算池的狀態

回傳:這台的名字與角色、驅動的名字;這份狀態多久以前的(`age_s`)、是否過時(`stale`);每台機器的狀態(`online`、`paused`、`yielded`、`offline`;要分出「正在算」與「閒著」,得等前台回報每台手上有幾份工作,之後補)、讓出原因代號(`pause`、`full_screen`、`on_battery`、`input`,沒有就是 null)、每個單位的狀態與借出的記憶體;每個模型放在哪些裝置、各算哪幾層。

參數:無。

層號從 1 起算、含頭尾,跟網頁與 `served_by` 一致。內容是本機介面 `/api/status` 與 `/api/pool` 整理過的版本,不放本機路徑與英文原因句子。

### `list_models`:能問哪些模型

回傳:每個模型的名字、版本指紋(清單裡權重的 sha256 前 12 碼)、大小、層數、狀態(`ready` 現在就能問、`downloaded` 運算池設定要服務它,但現在排不出來、`not_downloaded` 運算池沒有服務它,不管檔案在不在磁碟上)、不能問時的原因。

參數:無。

### `ask_model`:問一個模型,等它答完

回傳(下面叫「回答」,`job_result` 回的一模一樣):

```json
{
  "text": "…",
  "model": "Qwen/Qwen2.5-14B-Instruct",
  "model_revision": "599bab54075a",
  "finish_reason": "stop",
  "temperature": 0.7,
  "seed": 1234567,
  "sampling": null,
  "deterministic": true,
  "served_by": {"layers": [{"device": "mini.gpu", "first": 1, "last": 26}], "helpers": [], "by_helper": false, "carries": 0},
  "metrics": {"queue_ms": null, "load_ms": null, "first_token_ms": 0, "total_ms": 0, "input_tokens": 0, "output_tokens": 0, "tokens_per_second": 0},
  "interrupted": null,
  "warnings": []
}
```

- `metrics.queue_ms` 第一版是 null:前台還分不出排隊與讀前文各占多少,之後補。`metrics.load_ms` 是等模型載入等了多久,沒等就是 null;等過的話 `served_by` 裡也有,由幫手寫的回答在 `served_by` 裡另有 `helper`。模型先思考過的,回答裡另有 `thinking`。1.12 起，`served_by.layers` 的每一段多了 `computed_as`,也就是那個裝置用什麼方式算這個模型：寫得相同的裝置，寫出的字也相同。還沒問過那個裝置時不帶。
- `temperature` 是實際用的溫度,`seed` 是實際用來抽字的種子(要求給的或前台產生的),取最高分時是 null。`sampling` 只在要求的溫度沒照做時出現(例如還沒重建 App 的手機),寫明要求的、實際用的與原因。`deterministic` 為真的情況有兩種:取最高分,或照種子抽;同一個請求在任何一台整數引擎的裝置上都寫出同一段字。運算池現在只有整數引擎;以後混進浮點引擎(MLX、torch,抽到的字不同),這條要再改。
- 除了溫度與種子,還有 `top_k`、`top_p`、`presence_penalty`、`frequency_penalty`;`top_k` 與 `top_p` 只在溫度大於 0 時有作用。
- `interrupted` 不是錯誤:裝置中途讓出或離線時,回已經寫出的部分,`finish_reason` 是 `interrupted`,`interrupted` 說是哪幾台、原因代號,`warnings` 也寫一句。部分失敗不讓整個呼叫失敗。(前台自己的 `/v1/chat/completions` 不一樣:那邊斷掉的回答是錯誤，見 [joining.md](joining.zh-TW.md)。)
- `warnings` 放會讓結果變差、但不該拒絕的事,例如「要求的 temperature 0.7 這次用了 0」「回答到 `max_tokens` 就停了」。

參數:

| 參數 | 說明 |
| --- | --- |
| `model` | 必填,`list_models` 裡的名字 |
| `messages` 或 `prompt` | 二選一;`messages` 是 OpenAI 的格式,`prompt` 是只問一句的捷徑 |
| `system` | 選填 |
| `temperature` | 選填,預設 0 |
| `seed` | 選填;溫度大於 0 時沒給就由前台產生。回答裡的 `seed` 是實際用的種子,同一個請求加同一個種子,任何一台整數引擎的裝置都寫出同一段字 |
| `top_k`、`top_p` | 選填,只在溫度大於 0 時有作用:只從分數最高的幾個字裡抽,或只從機率加起來占這個比例的字裡抽(大於 0,最多 1) |
| `presence_penalty`、`frequency_penalty` | 選填,−2 到 2:字在這次回答裡出現過就扣一次分,或每出現一次扣一次 |
| `max_tokens` | 選填,預設 1024 (先思考的模型，思考也算在裡面) |
| `thinking` | 選填,true 或 false:可以選擇要不要先思考的模型(例如 Qwen4)思考與否;不給就照模型自己的預設。思考的內容在答案的 `thinking`,跟 `text` 分開;還在思考就到上限、一個字都還沒答時,`warnings` 會說 |
| `kind` | 選填:`interactive`(預設)或 `batch`,給一次要問很多題、只看平均速度的時候用;用 `start_job` 交一批時,每一題都要帶 |
| `timeout_seconds` | 選填,預設 300,最多 800(brunna 轉送一個呼叫最多等 900 秒) |

超過 `timeout_seconds` 就回 `timeout` 錯誤,但那一題不會停:錯誤裡帶它的 `job_id`,`next` 寫「之後用 `job_result` 拿;長的或要同時問好幾題,改用 `start_job`」。

### 一組非同步工具:`start_job`、`job_status`、`job_result`、`cancel_job`、`list_jobs`

為什麼要有:agent 一次送出的幾個同步呼叫,會被排成一個一個跑。要並行就先交、再查。

- **`start_job`**:回傳 `{"job_id", "state"}`,馬上回。參數二選一:`ask`(內容跟 `ask_model` 的參數一樣)或 `command`(命令工作,格式照 docs/job-contract.md)。問模型與命令工作是同一種 job,`job_id` 通用。
- **`job_status`**:回傳小東西:`state`(`queued`、`running`、`done`、`failed`、`cancelled`、`lost`)、寫出多少(`chars`、`thinking_chars`、`written_tokens`)與 `created_at`。參數 `job_id`;`wait_seconds` 選填,最多 60,狀態變了就提早回,只對問模型的 job 有用。命令工作可以用 `which` 代替 `job_id`(交件時的 key,或一組、一批的名字,就會回裡面的每一份),帶 `full` 會連環境的整份套件清單一起回。
- **`job_result`**:問模型的 job 回「回答」,跟 `ask_model` 一模一樣;命令工作回它的紀錄,帶 `output`(標了 `return` 的輸出的名字)就回那個輸出的位元組(base64);也可以用 `key` 代替 `job_id`。回答太長時用 `from_char` 與 `max_chars` 分段拿。還沒好時,問模型的 job 回 `not_finished` 錯誤(狀態寫在訊息裡),命令工作則回目前的紀錄。
- **`cancel_job`**:回傳取消後的 `state`。命令工作可以用 `key` 代替 `job_id`。
- **`list_jobs`**:回傳這個呼叫者的 job 與各自的 `state`,新的在前。參數 `state` 選填。

經 MCP 交命令工作，只收主人點名放行的專案（`callers`），由 brunna 說是誰在呼叫。用主人的名義交會被拒絕，因為它會用你的帳號執行，沒有沙箱：請自己用 `fjotur run` 交。

命令工作另外還有四個工具:

- **`job_format`**:回傳命令工作怎麼寫:有哪些欄位、會經過哪些狀態、`job_result` 給的紀錄長什麼樣子(繁體中文)。參數:無。
- **`job_room`**:回傳這台的命令工作能有多少記憶體:`now_gib`、`usual_gib`、`most_gib`;帶 `memory_gib` 時,再說要這麼多的工作各能同時放幾份。
- **`hash_path`**:回傳一個檔案或資料夾的 sha256 與位元組數,用路徑給輸入時要填。參數 `path`(絕對路徑)與 `files`(true 就再列出每個檔案)。
- **`submit_job`**:跟帶 `command` 的 `start_job` 一樣,是舊的名字;參數是 `job`。

問模型的 job 跑在主機裡,不跑在 MCP 程序裡:MCP 的壽命跟著 agent 的 session,主機是常駐的。本機介面在 `/api/asks` 收這些提問(五個請求見 [web-api.md](web-api.zh-TW.md#主機留著的提問apiasks)),紀錄存在主機的資料夾;MCP 只負責轉話。主機重開前沒做完的標成 `lost`,已經寫出的部分留著。命令工作仍在工作服務裡;`job_id` 以 `ask-` 開頭的是問模型,其他是命令工作,MCP 照前綴轉過去,對 agent 是同一套工具、同一種 id。命令工作的 `job_result` 照樣給每個輸出的絕對路徑,不搬檔案。

`python -m fjotur.job.mcp` 以前是只收命令工作的另一個伺服器,現在開的就是這一個。`submit_job` 跟 `start_job` 並存,舊名與舊參數(`which`、`key`)留著,等 brunna 上的呼叫者都換了再拿掉。命令工作的 key 不能以 `ask-` 開頭。

## 錯誤

工具執行失敗時,回**標成錯誤的工具結果**(`isError: true`),內容是一段 JSON 文字,不是一句 "Error: …",否則 agent 會把那句話當答案用。MCP 規定工具失敗要這樣回,而且這樣一定會送到 agent 的模型手上;JSON-RPC 的 error 只用在協定本身的錯(沒有這個方法、不是 JSON)。那段 JSON 裡有 `error`(英文一句)與:

- `code`:跟網頁同一套代號:`unknown_model`、`retired`、`not_allowed`、`driver_unreachable`、`not_driver`、`busy`、`timeout`、`not_finished`、`not_found`、`bad_request`、`failed`。
- `next`:下一步可以怎麼做,一句英文。
- 有效的選項,例如 `unknown_model` 附 `available`(現在能問的模型),找不到 job 時 `next` 說用 `list_jobs` 查;找不到的命令工作回 `bad_request`,`reason` 是 `refused`。

參數不合理(沒有這個模型、`max_tokens` 不是正數、`timeout_seconds` 超過 800)在跑任何東西之前就拒絕。打錯的 `job_id` 不會開一個新的 job。

## 在成員機器上

在成員上,`ask_model` 與 `start_job` 的 `ask` 會經會合點交給驅動,用起來一樣(角色是 `owner` 時);連不到驅動時回 `driver_unreachable`。`get_pool` 與 `list_models` 在成員上照樣能用(角色是 `owner` 時)。

## 以後才開的

- **改動類工具**(`pause_device`、`resume_device`、`set_lend`、`download_model`):主人在設定檔打開才出現在 `tools/list`;改整個運算池的只在驅動上。
- **進度通知**:同步的 `ask_model` 送 MCP progress 通知(已寫出的字數)。先看 Claude Code 會不會顯示,不會就不做。
