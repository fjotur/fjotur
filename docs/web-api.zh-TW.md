[English](web-api.md)

# 本機網頁與它的介面

最後更新:2026-12-23。狀態:照下面做;埠 47315,`fjotur open` 打開。設計稿(私有)是「個人版本機網頁」。

## 網頁與本機介面

- **網頁本身**(畫面、四種語言、所有前端程式):原始碼在 repo 根目錄的 `frontend/`(React、TypeScript、Vite、i18next、TanStack Query);`npm run build` 把產出寫進 `src/fjotur/web/`(`index.html` 加上檔名帶雜湊的 `assets/`),產出與原始碼一起提交,所以安裝 app 的人不需要 Node。改了前端就要重新建置再提交。`frontend/` 裡 `npm test` 跑資料整理與四種語言的測試,`npm run typecheck` 做型別檢查。之後的團隊版主控台與市場網站另開 repo,共用的元件與視覺規範等穩定了再抽成套件。
- **網頁背後的本機介面**(讀狀態、改設定、產生邀請):在主機裡。介面是網頁與主機之間唯一的接點;網頁不直接讀主機的檔案,主機也不知道網頁長什麼樣子。
- 對話頁呼叫同一個埠的 `POST /v1/chat/completions`(帶本機權杖),介面替它加上前台的金鑰再轉過去,串流照樣逐段傳回;網頁拿不到金鑰,也不用開跨來源的權限。在成員上,介面經會合點把問題交給驅動,答案照樣傳回來,逐段或整份都可以;交過去的只有 `model`、`messages`、`temperature`、`max_tokens`、`seed`、`top_k`、`top_p`、兩種懲罰與 `enable_thinking`,其他欄位不會帶過去。角色不能問的機器回 403 `not_allowed`,沒有池子憑證的機器回 404 `not_driver`。

## 只給這台的瀏覽器用,而且要防別的網站

介面只聽 127.0.0.1。這還不夠:使用者瀏覽器裡開著的**任何網站**都能對 127.0.0.1 送請求，同一台電腦的其他帳號也能。所以:

- 對 `/api/` 與 `/v1/` 的每個請求，連讀取也是，都要帶**本機權杖**。(匯出的連結把它放在網址裡;批次 API 用的是入口的金鑰。)主機送出的東西裡都沒有它：它在設定檔旁的 `secrets/page-token.json`,只有主人讀得到(權限 600)。`fjotur open`、圖示與安裝程式會在同一個資料夾寫一個也只有主人讀得到的小網頁檔，讓瀏覽器打開那個檔案，它再轉到 `http://127.0.0.1:47315/#token=…`。瀏覽器不會把 `#` 後面的內容送給任何伺服器，網頁會馬上把它從網址拿掉、存在那個瀏覽器裡，而負責打開瀏覽器的程式只拿到檔名。`fjotur open --no-browser` 會印出完整的網址，讓人自己貼上。
- 主機或電腦重新啟動時權杖不變。1.11.2 或更新版本的第一次啟動，以及網頁的埠被別的程式佔住 30 秒以上時，會換一把新的;這時要重新打開網頁。**這樣擋不住的:** Fjotur 沒在跑的時候，別的帳號可以聽在它的埠上，這時用瀏覽器打開網頁的網址，就會把權杖交給那支程式。
- 主機檢查 `Host` 是 `127.0.0.1:<埠>` 或 `localhost:<埠>`(擋 DNS rebinding),帶權杖的請求再檢查 `Origin` 是自己。
- 回應不加允許跨來源的標頭。
- **批次的權杖**(2026-12-15):在驅動上，主機每次啟動時還會多寫一把權杖，放在設定檔旁的 `secrets/batches-token.json`(`{"token", "port"}`,權限 600),給這台上替好幾個人交批次的程式用。它只開得了 `/api/batches…` 與 `/api/plans…`,並讀得到 `/api/models`、`/api/pool` 與 `/api/status`;拿不到金鑰、入口、問答、設定、邀請，也不能退出池子。在這兩組路徑裡，它也不能刪除批次(刪除只有主人能做)。主機每次啟動都會換一把新的權杖，所以程式被 `bad_token` 拒絕時，要重讀一次那個檔案。它的每個請求都要在 `X-Fjotur-Caller` 寫明是替誰交的(1 到 40 個英文字母、數字、`-` 或 `_`),主機把這些批次記在 `local:<名字>` 底下，跟主人自己的、池子裡每台機器的都分開，所以這支程式讀不到主人的批次，也冒充不了任何一台機器。下載連結(`?token=`)仍然只認網頁的權杖。不是驅動的機器沒有批次的權杖，那個檔案會被刪掉。

## 讀

| 介面 | 回傳 | 用在哪一頁 |
| --- | --- | --- |
| `GET /api/status` | 這台的 `status.json`(原樣),含 `role`(`owner` 或 `supplier`,只給畫面顯示,擋不擋由驅動決定);主控上另有 `pool_network`(`home network` 或 `tailnet`,池子的機器從哪種網路連進來) | 本機設定、每一頁右上角這台的狀態 |
| `GET /api/pool` | 驅動的 `pool.json`(含 `machines`),多 `driver`(驅動的名字)。成員上(角色是 `owner`)回驅動交來的同一份,多 `via`、`age_s`,超過 45 秒沒更新加 `"stale": true`;從沒拿到過回 404 `driver_unreachable`;角色不能看回 403 `not_allowed`;這台被移出池子時回 409 `taken_out`,帶 `driver`(驅動的名字，不知道就是 null):連續問兩次池子都不認得這台才說，又被認得就不再說(2026-12-25 起)。 | 總覽、模型、新增裝置 |
| `GET /api/catalog` | `models/catalog.json`(原樣)。模型可能有 `coding`：`"no"`(接得上寫程式的工具，但寫不出程式)或 `"recommended"`(寫程式建議用它，最多一個);沒有這一項就是沒試過，或證據還不夠。`slow_without_card` 是 `true`：沒有放得下它的 NVIDIA 顯示卡時，寫得很慢 | 模型(算「放得下哪些」) |
| `GET /api/models`(2026-12-16) | 池子在服務的模型與各自載入的狀態,`{"models": [{"id", "state"}]}`;屬於批次合約(見下面) | 交批次的程式 |
| `GET /api/endpoint`(帶權杖,因為會回金鑰) | `{"url": "...", "key": "..."}`:在驅動上是前台的入口與金鑰；在別台上是那台自己的位址與自己的金鑰，由驅動回答(見下面**每台機器上的 API**),沒有時回 409 `api_not_here` | API 存取 |

`machines` 的每一台多 `role`:驅動依自己的名單給的角色(不是那台自己說的)。`supplier` 的機器(別人借進來的)不會被排上任何含提問內容的工作(模型的主線、幫手、命令工作),它的單位停在等待,`waiting_for` 說明原因;網頁在那台的卡片上說「借出,但不處理你的內容」。這是核心的隱私規則,任何設定都不能放寬。

**還用不到的顯示卡：** 這台機器有 Fjotur 還不能用來運算的顯示卡時，`GET /api/status` 會多 `unused`:`[{"kind": "amd", "model": "AMD Radeon RX 9060 XT", "memory_total_bytes": 17095983104}]`。`kind` 是小寫的廠牌；叫不出型號時，`model` 是 null。處理器內建的顯示不會列。`GET /api/setup` 的 `machine` 裡也有同樣的欄位。目前只有 Linux 機器上的 AMD 顯示卡會列出來。

**版本(2026-12-09):** `machines` 的每一台多 `version`(那台跑的 fjotur 版號，例如 `"1.5.0"`)與 `wire_versions`(那台會講的協定版本，`[最舊, 最新]`),是那台的主機自己報的;`pool.json` 最上層也有驅動自己的 `version` 與 `wire_versions`。每台原本就有的 `wire` 是另一回事：那台的主機跟驅動談定要用的那一個協定版本(一個數字)。版號取跑的那份程式旁邊的 `pyproject.toml`(部署的副本旁邊可能有舊的安裝，那份的版號不準),裝好的套件才用套件的版號。網頁拿每台的跟驅動的比，不同就在總覽上方說是哪台;還沒更新的舊主機不報這兩個欄位，也算不同(版本不明)。開發中部署的版號都是 `pyproject.toml` 的那一個，所以只有正式版之間才看得出不同。兩台的 `wire_versions` 範圍沒有交集時根本連不上(`wire.py` 會說要更新哪一台),有交集、只有版號不同時還能一起用。

**連線方式:** `status.json` 與 `machines` 的每一台多一個可選的 `network`:`{"kind": "wired" | "wifi", "round_trip_ms": 9.4}`。`kind` 是這台連到池子用的網路介面是有線還是 Wi-Fi:主機看往池子位址的路由走哪個介面(macOS 用 `route` 與 `networksetup`,Windows 用 `Find-NetRoute` 與 `Get-NetAdapter`,Linux 用 `ip route` 與 `/sys/class/net`),走的是 VPN 之類的通道或本機位址時，改看往外的路由，也就是通道本身走的介面；每 5 分鐘看一次，看不出來就不給 `network`。`round_trip_ms` 是驅動在那台的裝置加入時量到的來回時間(取那台各裝置最短的),由驅動補進 `machines`;那台的 `status.json` 從它留的池子畫面讀同一個數字，驅動自己沒有。總覽的機器卡寫「有線」或「Wi-Fi · 來回 9 毫秒」;正在跑的模型分在兩台以上、其中有走 Wi-Fi 的,標題下多一行「pc 用 Wi-Fi 連線,接網路線會更快」。只放在一台上時不提,因為那時沒有東西要經過網路。沒有這個欄位時畫面什麼都不寫。

**顯示名稱與每個單位的硬體(2026-12-09):** `machines` 的每一台多一個可選的 `display_name`:有人替這台取的名字(1 到 40 個字元，沒取就不帶),網頁有它就顯示它，沒有就顯示機器本身的名字。機器本身的名字(`machines` 的鍵、單位名稱的前半)不會變，憑證、成員資格、紀錄都照舊用它。每台的 `units` 裡，每個單位多 `kind`(`nvidia`、`mac`、`cpu`)與 `model`(系統報的型號原字串，例如 `"NVIDIA GeForce RTX 4070 Ti"`、`"Apple M4"`、處理器的型號);看不出來就不帶。有兩張以上的卡時，每張卡是自己的單位(`card0`、`card1`…),各帶自己的型號;只有一張時單位還是叫 `card`。網頁顯示型號，不顯示單位名稱;型號要不要縮短(例如只寫 RTX 4070 Ti)由網頁決定。

**單位借出去做什麼(2026-12-10):** `units` 裡的每個單位，以及本機 `status` 的 `lent` 裡的每一項，多一個 `does`:`commands` 是借給指令工作的單位(設定裡 `engine = "program"`),`model` 是借給模型層的單位。兩種單位可能用同一顆處理器(例如 PC 的 `pc.cpu` 與 `pc.programs` 都報 `kind: cpu` 和同一個型號),網頁靠 `does` 分開，不把它們當成兩顆處理器編號。`lendable` 說的是這台的硬體能借多少，跟用途無關，所以沒有這個欄位。主機的版本比這次舊時不帶 `does`。只在某段時間借出的單位(2026-12-16 起)另外有 `hours`(時段，例如 `"22:00-07:00"`)、`open`(現在有沒有借出)、`closes_at`(沒借出時是 null)與 `opens_at`,後兩個是從 epoch 起算的秒數;見 [host.md](host.zh-TW.md)。

**主控也在 `machines` 裡，指令工作也是單位(2026-12-10):** 早期建的池子，主控沒有自己的憑證(現在 `fjotur pool create` 會給它一份),不會像其他機器那樣透過交會點回報，所以以前 `pool.machines` 沒有它。現在主控的主機把自己的回報寫進 `status.json`,前台再交給交會點，所以主控也出現在 `machines`,帶 `os`、`version`、`hardware`、`units`,`role` 是 `owner`,有人替它取名就帶 `display_name`,其他機器沒借出單位時也一樣。主控的 `units` 只有它借出的單位，不含前台、交會點與指令工作服務本身。主控設定裡的 `[commands]`(它自己跑指令工作，借出 `threads` 與 `memory_gib`)回報成單位 `<主控>.commands`,`does: commands`,`kind`/`model` 是處理器的，`memory_bytes` 是借出的量;status 的 `lent` 也有這一項。它跟其他機器的 program 單位用途相同，只是由主控的指令工作服務自己跑，所以多了 `callers`(誰可以送指令工作),這一項不在單位裡。改名：在主控自己的頁面可以替池子裡任何一台改名，包括主控;在其他機器的頁面，角色看得到池子的也可以替主控改名。

**最多借出多少，以及在跑的模型用了多少(2026-12-22):** `GET /api/pool` 多一個 `lent_most`:`{"bytes": 56908316672, "from": 1798020000.0, "until": 1798041600.0}`,是接下來 24 小時裡，照各單位設定的時段，所有機器同時借給模型最多的量，以及這段時間第一次從什麼時候開始、到什麼時候結束(Unix 秒)。現在就是最多時 `from` 是 null，一整天都這樣時 `until` 是 null。只是因為主人在用而暫時不借的單位算在內;超過 45 秒沒回報或暫停的機器、`supplier` 的機器、借給指令工作的單位不算。沒有借出任何東西時是 null，前台還沒說有哪些機器時沒有這一欄。它只是加總，放不放得下仍以排法為準。`models` 裡每個模型有 `holds`,照裝置列:`planned_gib` 是放在那裡的權重，加上對話在服務長度下最多要記的量,`loaded_gib` 是現在已經載入的量(裝置說得出來時另有 `room_gib`,是它說現在最多放得下多少);各裝置的 `planned_gib` 加起來，就是在跑的模型用了多少。這兩個的意思之後不變。

網頁每 2 秒重讀一次(TanStack Query);`reported_at` 超過 45 秒的機器標成「最後已知」。之後如果要更即時,再加一個 `GET /api/events`(Server-Sent Events),不是第一版的必要。

## 寫(都要帶本機權杖)

| 介面 | 內容 | 對應的指令 |
| --- | --- | --- |
| `POST /api/pause`、`POST /api/resume` | 無 | `fjotur pause`、`fjotur resume` |
| `PUT /api/lend` | `{"units": {"<單位>": {"memory_gib": 48, "threads": "8"}}}` | `fjotur lend` |
| `PUT /api/yield` | `{"full_screen": true, "on_battery": true, "input": false, "active_seconds": 60, "away_minutes": 10, "keep_free_gib": 8, "lend_at_most_gib": null, "short_of_memory": "by_busy"}`(只送要改的) | 設定檔的 `[yield]` |
| `POST /api/invite` | `{"name": "macbook"}` → `{"invite": "fj1.…", "join": "fjotur join fj1.…", "expires_at": <Unix 秒>, "role": "owner", "sees_content": true}`;`invite` 只有邀請本身,`fjotur join` 問的時候貼上就好,`join` 是整句指令;`sees_content` 為 false(`supplier`)時,網頁提醒那台不會讓池子變快 | `fjotur invite` |
| `POST /api/models/<模型名>/download`、`DELETE /api/models/<模型名>` | 無 → `{"models": [池子在跑的模型], "restarting": false}`。下載就只是下載：下載到驅動，和池子裡會跑這個模型的其他機器(各看自己的硬碟，放不下就在那台寫明)；正在跑的不變，什麼都不會重新啟動。要跑它用 `PUT /api/serve`。`DELETE` 停下還沒完成的下載，或從同時跑的幾個模型裡拿掉一個(有請求或批次在跑時回 `busy`；檔案留在硬碟上) | 池子在跑的模型會自動下載 |
| `DELETE /api/models/<模型名>/files`、`POST /api/files-gone/seen` | 無 → 202 `{"asked": [機器], "not_asked": [機器]}`:刪除池子沒在跑的模型的檔案，驅動和其他開著的機器都刪;`not_asked` 是有檔案但沒開著、或是舊版的機器。每台只拿到模型的名字，用自己的目錄算出是哪些檔案，只刪 Fjotur 下載到自己模型資料夾裡的，結果寫在 `model_files`(見下面);一個要求 60 秒內有效。模型的文字檔(幾 MB，幾個模型共用)會留著。正在跑或正在換的模型回 `served` 或 `busy`(409)。`seen`:這台的主人看過 `files_gone` 了 | 無 |
| `POST /api/endpoint/key` | 無 → 所問的那台的新 `{"url", "key"}`,舊的立刻失效 | `fjotur endpoint --new-key` |
| `POST /api/leave` | 還沒做:回 501 `not_built`,請在終端機用 `fjotur leave` | `fjotur leave` |
| `PUT /api/machines/<機器本身的名字>` | `{"display_name": "書房的 Mac"}` → `{"machine": "mbp", "display_name": "書房的 Mac"}`;送空字串就拿掉，回 `"display_name": null`,改回顯示機器本身的名字 | 無 |
| `DELETE /api/machines/<機器本身的名字>`(2026-12-25 起) | 無 → `{"machine": "mbp", "removed": true}`:把那台移出池子，幾秒內從 `pool.json` 消失，它的憑證也不能再進來(要再加入得給新的邀請)。只在驅動上。404 `not_found`:沒有這個成員;409 `is_driver`:驅動自己，不能移除 | `fjotur pool remove` |

只在驅動上做的寫入(邀請、模型、開關某台的 API),在成員上回 409 `not_driver`,body 多 `"driver": "<驅動的名字>"`,網頁說「這要在 <驅動> 上做」。`POST /api/invite` 可帶 `"role"`(預設 `owner`)。

**每台機器上的 API:** 池子主人的每一台機器，只要驅動允許，就在自己的 `http://127.0.0.1:47312/v1` 用自己的金鑰回答池子的 API。用角色是 `owner` 的邀請加入的機器，一開始就是開的；在有這個功能之前加入的是關的，要去打開；`supplier` 一律沒有。

- `PUT /api/machines/<機器>/api`(帶本機權杖，只在驅動上):body `{"on": true}` 或 `{"on": false}` → `{"machine": "mbp", "on": true}`。關掉後約一秒內，那台的程式正在用的連線就會中斷；它照樣借出運算。錯誤：400 `bad_request`;403 `refused`(`supplier`);404 `not_found`(沒有這台機器);409 `not_driver`,池子的機器沒有各自的憑證時是 409 `refused`。
- 驅動上的 `GET /api/pool` 多了 `api_on`:已經打開的機器名單。
- 成員上的 `GET /api/endpoint` 和 `POST /api/endpoint/key` 回 409 `api_not_here` 時，會帶 `why`:`not_told`(還沒連到驅動)、`driver_older`(驅動的版本還不支援，要先更新它)、`off`(到驅動上替這台打開)或 `port_taken`(這台有別的程式在用 47312)。
- 在那裡會回答的：四種格式裡問模型的請求，以及模型的清單。`/v1/files` 和 `/v1/batches` 只在驅動上回答，在這裡回 404,code 是 `driver_only`。網頁送來的會被拒絕，回 403(帶 `Origin`,或 `Host` 不是這個位址)。驅動同時替一台機器處理八個請求，更多的在那台上排隊等；每台每分鐘最多收 120 個新請求，超過就回 429,附 `Retry-After`。

改名在驅動和成員上都能做：在成員上，主機用自己的憑證向池子的會合點提出;在驅動上，主機直接記下來。兩邊最後都寫進池子的成員資料夾裡的 `names.json`,改完立刻出現在 `pool.json`。每台都能改自己的名字;角色是 `owner` 的機器也能改別台，角色是 `supplier` 的只能改自己。錯誤的代號:`bad_request`(內容不對、超過 40 個字元、含換行之類的控制字元)、`refused`(403,例如改別台但角色不行、池子裡沒有這台)、`unreachable`(502,連不到驅動，什麼都沒改)、`not_member`(409,這台不在任何池子裡)。

**借多少跟著機器的狀況變(2026-12-11):** `[yield]` 多了三項，改了立刻生效，不用重啟，在網頁上改或直接改設定檔都一樣(設定檔寫錯時什麼都不變，主機的記錄會說錯在哪)。`keep_free_gib` 是至少留給主人多少 GiB,`null` 就是用這台的預設，也就是總記憶體的五分之一，至少 4 GiB。`lend_at_most_gib` 是模型和指令工作加起來最多借多少，`null` 就是不設上限。`short_of_memory` 決定空間不夠時誰先讓，有三個值:`by_busy`(預設，看模型忙不忙：模型在回答時先停指令工作，閒著時先讓模型交出)、`stop_commands`(先停指令工作)、`move_model`(先讓模型交出)。這幾項在網頁上的用字見 product.md「借多少跟著機器的狀況變」。

status 的 `yield.memory` 回報現況:`keep_free_gib`(設定值，沒設是 null)、`keep_free_default_gib`(這台的預設)、`lend_at_most_gib`、`short_of_memory`、`total_gib`、`available_gib`(可用的記憶體，檔案快取算在內;有上限時，不超過上限還剩的)、`limit_gib`(Linux:Fjotur 所在的容器或服務最多能用多少;沒有上限是 null)、`pressure`(macOS 與 Linux 的系統壓力:`normal`、`warn`、`critical`,Windows 是 null)、`models_gib`(借給模型單位的量;交出去時也照樣留著，指令工作不會佔到它的位置)、`room_gib`(指令工作現在還能多用多少)、`taking_jobs`(是否收新的指令工作)、`short`(空間不夠的原因，空間一回來就是 null,但要等空間撐過 30 秒,`taking_jobs` 才會變回 true;是代碼加數字:`{"code": "pressure", "level": "warn"|"critical"}` 系統說壓力高、`{"code": "commit", "left_gib": 1.5}` 還能承諾給程式的記憶體快用完(Windows)、`{"code": "below_keep", "short_gib": 3.8}` 比留給主人的少了多少、`{"code": "limit", "short_gib": 0.6, "limit_gib": 6.0}` 在那個上限之下還差多少)、`stepped_aside`(因為記憶體交出去的模型單位:`for_s` 已經多少秒、`back_after_s` 再多少秒才能回來、`why` 當時為什麼交出去，寫法跟 `short` 一樣，之後不變、`lacks_gib` 還要多空出多少記憶體才會回來，0 就是已經夠了，只等它撐住;1.12 起也包括主機啟動後、因為記憶體不夠還沒啟動過的單位:`not_started` 是 true,`back_after_s` 是 0,記憶體剛好夠、而且維持最多一分鐘就會啟動,`shortage` 說怎麼做有幫助，寫法跟 `GET /api/setup` 的 `models[].shortage` 一樣，它的 `lacks_gib` 與 `keep_free_gib` 都多算 0.5 到 1 GiB(看機器的記憶體多大),讓模型能一直跑:還沒空出那麼多時也可能先啟動，外面的 `lacks_gib` 與 `short` 說的是同一個數字;沒有差多少可說時是 null)、`last`(最近一次做了什麼，也是代碼:`stepped_aside`、`came_back` 與 `opened`(單位的時段開始了，在等空間)、`waits_to_start` 與 `starts`(第一次啟動時等過記憶體)帶 `units`,`stopped_jobs` 帶 `jobs`,`nothing_left`;加上 `ago_s` 多少秒前)。模型單位因為記憶體交出去、而主人沒有讓這台讓出時,`yielding` 是 `{"held": true, "for": "memory"}`,網頁與選單列照 `heldFor.memory` 顯示。主機沒辦法讀記憶體時 `yield.memory` 是 null。

交出去的模型單位至少過 10 分鐘才回來，而且要連續 2 分鐘放得下留給主人的量、模型要用的量，再加總記憶體的四十分之一(0.5 到 1 GiB 之間)。回來後一小時內又得交出去的，這次要等的時間是上次的兩倍，最長 2 小時。

每台機器告訴池子的自己的狀況(`GET /api/pool` 的 `machines`)裡，有單位因為記憶體交出去時會帶 `aside`,沒有就是 null:`{"units": ["pc.cpu"], "why": {"code": "below_keep", "short_gib": 0.6}, "back_after_s": 420, "lacks_gib": 1.3, "short": null}`,意思跟上面相同;`short` 是那台現在記憶體為什麼不夠，寫法跟 `yield.memory` 的一樣:`back_after_s` 與 `lacks_gib` 都是 0 時，還擋著它的就是這一項(系統說記憶體吃緊)。主控機上，只有它自己的主記憶體在借時，`GET /api/status` 會帶 `would_lack_gib`:清單裡每個模型還要在這台多空出幾 GiB 才能一直跑，0 就是夠，跟 `PUT /api/serve` 的算法一樣;有別台或顯示卡也在借時就沒有這一項。模型因為這個原因沒有人服務時，送來的請求會收到 503 `not_served`,說明它是為了留足夠的記憶體給機器的主人才停的、在那台關掉一些程式就能讓它回來、大約幾分鐘後會再試;不會說出是哪一台。

指令工作不再需要固定的量:`[commands]` 和 program 單位的 `memory_gib` 都可以不寫，不寫就是照當下的空間收工作，`lent` 與 pool.json 的單位這時回報的 `memory_bytes` 是現在的空間(取整數 GiB)。寫了就是它們的上限，舊的設定照常。

`does: commands` 的單位多一項 `jobs`(2026-12-14):`{"running": 1, "queued": 6, "memory_bytes": 9126805504}`。`running` 是這台現在在跑的指令工作數;`queued` 是排隊還沒開始的(所有呼叫的人加總);`memory_bytes` 是跑著的工作現在實際用掉的記憶體總和，量法跟工作紀錄裡的 peak 相同(Mac 是行程群組的 phys_footprint 加總，其他系統是 RSS 加總)。指令工作服務每 5 秒說一次;服務沒在跑、或還沒說過時，沒有這一項。工作服務在別台、這台只是幫它跑工作時，`jobs` 只有 `running`(1.12)，數字一變就說一次；排隊的有幾個、每個工作用掉多少記憶體，在工作服務那台看。網頁用它判斷機器在跑指令工作，不是閒置。

**`GET /api/jobs`(2026-12-14):這台的指令工作。** 只在這台自己的網頁(127.0.0.1)上有，給主人看。回 `{"jobs": [...], "room": {...}}`。`jobs` 是每個呼叫的人在跑和排隊的工作，跑著的在前，排隊的照開始的順序，每份有 `job`、`caller`、`key`、`state`、申請的 `memory_gib` 與 `threads`、`held_gib`(跑著的最近 30 秒那一點的用量)、`started`、`waiting`(排隊的為什麼在等)、`place`(排隊的第幾個開始,1 是下一個),以及 `start_by`。`start_by` 是假設只有這台的工作會讓它等、而且前面的工作一份接一份跑滿各自的 `max_minutes` 時，最晚幾點開始。它只是上限，不是預估：工作常常比較早結束，但別的程式佔著記憶體時，可能還要等更久。`room` 是指令工作能有多少記憶體(`now_gib`、`usual_gib`、`most_gib`,說明見 job-contract 的 `room`);工作服務還沒說過時是 null。

做法：主機約每秒看一次，用「可用的 − 主人要留的 − 模型單位還沒用到的那部分」算出空間。可用的量在 macOS 照活動監視器的算法，用總記憶體減掉程式自己的記憶體(不含可清除的)、聯動的和壓縮的;系統自己的可用比例(`kern.memorystatus_level`)量過不準：在 64 GiB 的 mini 上拿走 8 GiB,它還是停在 91%。Windows 用 Task Manager 的「可用」,Linux 用 MemAvailable。主機所在的群組在 Linux 上有記憶體上限時(容器的 `--memory`,systemd 服務的 `MemoryMax` 或 `MemoryHigh`,設在它自己或上面任何一層都算),空間也不會超過「上限還剩的 − 模型單位還沒用到的那部分」,檔案快取算成還剩的;主人要留的只從整台機器算，不再從上限裡扣一次，上限之下的餘裕是上限的二十分之一。上限剩不到四十分之一時，不管答應了多少都算不夠;剩不到百分之一(或比答應的還少了上限的十分之一)時，連看兩次都這樣就全部讓出;別的程式吃得快，5 秒內就會用滿上限時，也一樣(指令工作用掉主機告訴它可用的空間不算)。主機每一兩秒看一次，所以每秒吃掉 1 GiB 左右的程式還是可能先把上限用滿，那時系統會結束這個群組裡的某個程式。模型的權重是從檔案映射進來的:macOS 與 Linux 會把映射進來的權重算成可用的檔案快取，所以模型還沒用到的那部分是「借出的量 − 這個程序自己的記憶體」;Windows 不把正在用的映射頁算成可用，所以是「借出的量 − 程序在記憶體裡的全部」。兩種算法都只把權重扣一次，不會扣兩次。macOS 與 Linux 實測過(2026-12-24,映射並讀完 768 MiB 的檔案，可用的量變動約 20 MiB 以內，也沒有算成這個程序佔的);Windows 這項是照系統文件和程式推的，沒有實測。模型停著(交出去或主人在用)時，整份照樣留著。再多留一點餘裕(總記憶體的二十分之一，至少 2 GiB),剩下的才給指令工作;每份工作開始前還要扣掉正在跑的工作還可能長大的量。空間一不夠(或系統說壓力到 warn、Windows 可承諾的記憶體剩不到 2 GiB),就立刻不收新的工作;持續 6 秒以上，才照 `short_of_memory` 的順序停掉這台最晚開始、而且佔著記憶體的一份工作(重新排隊，不算進它的失敗次數),或讓模型交出。每停一份，都要等它真的結束、再過 20 秒重新看過，才會決定下一步。系統說壓力到 critical 時，全部一次讓出。模型交出後至少 10 分鐘才會回來，而且要連續 2 分鐘有它的空間。空間恢復後要連續 30 秒都夠，才重新收工作。

錯誤一律回 `{"error": "<英文一句>", "code": "<固定的代號>"}`;網頁依代號顯示四種語言的訊息,英文那句只在沒有對應代號時顯示。

## 模型載入與閒置

設計在 [idle.md](idle.zh-TW.md)。`pool.json` 的 `models.<模型>.warmth`:

```json
{"state": "warm", "idle_after_s": 900, "cold_at": 1764652000.0}
```

- `state`:`cold`(排好了,沒載入)、`warming`(載入中)、`warm`(載入好了)。驅動是舊版時沒有 `warmth`,當成 `warm`。
- `models.<模型>.working`(在 `warmth` 旁邊,不在裡面):現在有沒有請求正在回答(`true`/`false`)。網頁只在它是 `true` 時把那些裝置標成「運算中」、格子用強調色;載入著但沒在回答是「已載入」。主機沒給這個欄位時當成 `false`。
- `idle_after_s`:最後一個請求之後多久放掉;`cold_at`:`warm` 時預計幾點放掉(Unix 秒)。
- `warming` 時多 `devices` 與 `eta_s`:`devices.<單位>` 是 `{"done": 已在記憶體的位元組, "total": 全部的位元組, "ready": 載入好了沒有}`,那台是舊版、不回報進度時,`done` 與 `total` 都是 `null`(顯示「載入中」不帶百分比),載入好了也還是 `null`,所以好了沒有要看 `ready`;知道大小的,載入好時 `done` 等於 `total`。`eta_s` 是估的剩餘秒數(由最慢的那台決定),有一台不回報就是 `null`。進度每半秒更新一次,`pool.json` 在前台每一輪 look 時寫,所以網頁看到的會落後一兩秒。
- `model_files`(在 `/api/status`,和 `/api/pool` 裡的每台機器;舊版沒有):`{"<模型>": {"disk_bytes": 刪掉檔案會清出多少, "removal": {"state": "waiting" | "done" | "failed", "at", "by": 在哪一台要求的, "freed_bytes", "why", "words"}}}`。`why`:`in_use`(正在讀或寫)、`own_use`(這台的設定指名要用，或正在跑)、`own_folder`(主人自己指定的模型資料夾)、`not_ours`(不是 Fjotur 下載的樣子)、`link`、`expired`、`unknown_model`、`error`。
- `files_gone`(在 `/api/status`):`[{"model", "freed_bytes", "at", "by"}]`,別台要求在這台刪掉的，直到這台的主人看過。
- `models.<模型>.measuring`(也在 `warmth` 旁邊):池子第一次啟動時，前台在開放請求之前先量來的裝置(先量每層的時間，再量好幾份同時跑),要好幾分鐘;這段時間是 `{"since": 開始量的 Unix 秒, "step": "layers" 或 "together", "eta_s": null}`,其他欄位都不是現在的狀態，前台的 port 也還沒開。「together」那一步從 4 份起，量到每份每字超過預算(預設 50 毫秒)就停，所以慢的裝置很快就量完。量完、開始服務後是 `null`;已經在服務時才來的裝置也會量，但不算 `measuring`。`eta_s` 目前一律是 `null`。主機每次啟動前台時會先刪掉上一個前台留下的 `pool.json`,所以量之前的幾秒 `GET /api/pool` 只有 `age_s: null`。
- 問題的回答 `metrics` 多 `load_ms`:這一題等模型載入的毫秒(沒等就是 null);`first_token_ms` 從模型就緒才開始算。

`PUT /api/idle`(帶本機權杖,只在驅動上):body `{"minutes": 5}`(0 到 1440;0 = 答完就放),回 `{"idle_minutes": 5, "restarting": true}`。寫進設定的 `[front] idle_minutes`,主機重開讓前台用新的值(約十幾秒內網頁會短暫連不到前台)。不是數字或超出範圍回 400 `bad_request`;不是驅動回 409 `not_driver`。

`POST /v1/models/load`(帶入口的金鑰，或在驅動那台經過網頁；可以提問的其他機器，也能用自己的 API 位址):內容是 `{"model": "<名字>"}`，不能有別的，馬上回 202 `{"model", "state"}`，`state` 跟 `warmth` 裡的一樣。意思是等一下要問這個模型：狀態是 `cold` 的話就開始載入。它不算一次提問：模型照平常的閒置時間放掉;在有人真的提問以前，要從放掉算起再過同樣久，才會這樣載入第二次。現在沒有排上的模型(記憶體不夠、主人正在用或暫停了)維持原樣，`state` 是 `cold`。每個呼叫者一分鐘最多 6 次，不分模型，超過回 429。網頁在有人開始在對話框打字時送出，只帶模型的名字，不帶打的字。在不是驅動的機器上，網頁自己的路徑回 404 `not_driver`。

`PUT /api/context`(帶本機權杖，只在驅動上):body `{"model": "Qwen/Qwen3.5-4B", "tokens": 32768}`,是這個模型一個請求最多能用幾個位置(提示加上回答),只能是 2048、4096、8192、16384、32768、65536、131072 其中之一。回 `{"model": …, "tokens": 32768, "restarting": false}`。它會以 `--context-of MODEL=TOKENS` 寫進設定的 `[front] args`,並告訴正在跑的前台;前台不重開、也不重新載入任何東西，直接把這個模型重排。只有沒有前台可以告訴時，主機才會重開(`"restarting": true`)。有沒有生效，看池子的狀態：每個模型有 `context`(現在照多少位置服務)和 `contexts`(8192 到 131072 每一檔，在現在這些裝置上放不放得下:`{"fits": true, "seats": 2, "kept": 4, "devices": [...]}`,`kept` 是會留住幾段答完的對話;或 `{"fits": false, "why": "..."}`,排版算得出缺什麼時另有 `missing`,是模型檔本身不夠長時另有 `file_positions`,也就是那個檔最多幾個位置)。放不下的長度前台會拒絕，並保留原本的長度。2026-12-16 起每個模型還有 `context_asked`(選的長度)和 `context_back_at`:如果因為只在時段內借出的機器已經收回、或十分鐘內要收回，使得 `context` 比選的短，這裡是又能照 `context_asked` 服務的時間(從 epoch 起算的秒數),否則是 null;這段期間比 `context` 長的請求會馬上被拒，並附上這個時間。離開的裝置回來時，模型會自己照 `context_asked` 重新排過。1.12 起每個模型還有 `kept_if`:沒有記住任何一段答完的對話(`kept` 是 0)，而且是池子自己這樣決定的時候，這裡是最多同時幾個請求就記得住、記得住幾段(`{"seats": 1, "kept": 1}`),否則是 null;縮短長度就記得住的話，看 `contexts`。另有 `context_for_kept`:`context` 比 `context_asked` 短，只是因為設定了要記住幾段對話(`--keep`)時是 true;由池子自己決定記幾段時，不會為了記住而縮短長度。驅動上的 `fjotur status` 會把這兩件事寫成文字。池子沒服務這個模型回 404 `unknown_model`;其他數字回 400 `bad_request`;不是驅動回 409 `not_driver`。

`PUT /api/seats`(1.12 起，帶本機權杖，只在驅動上):body `{"model": "Qwen/Qwen3.5-4B", "seats": 2}`,是這個模型同時處理幾個請求：1 到 4，或 `null`,由池子照裝置量到的結果自己決定，也就是沒設過時的做法。照量到的個數會留不住任何對話、少幾個就留得住時，池子會在同樣的裝置上選還留得住的最多個數;怎麼減都留不住，或個數是人選的，就不會為此減少。回 `{"model": …, "seats": 2, "restarting": false}`。做法跟長度一樣，寫進 `[front] args`(`--seats-of MODEL=N`,或 `MODEL=auto`)並告訴正在跑的前台，前台重新排過，不用重開;`null` 一定會重開主機(`"restarting": true`),因為幾個最划算要在裝置加入時量。換長度時會保留，`contexts` 也照這個數字算。池子的資料裡每個模型有 `seats`(現在是幾個)、`seats_asked`(主人選的，由池子決定時是 null，這時 `seats` 可能大於 4),以及 `seat_choices`:1 到 4 各自在現在的 `context` 下放不放得下，`{"fits": true, "kept": 1}` 或 `{"fits": false, "why": "...", "missing": {...}}`,意思跟 `contexts` 相同。它們和 `contexts` 在重新排過之後的幾秒內一個一個算，還沒出現的數字就是還不知道(裝置沒變時，長度會先留著之前算的)。已經知道放不下的會回 409 `does_not_fit`(算得出缺什麼時附 `missing`),什麼都不改;其他錯誤跟長度的一樣。人數變少時，可能又放得下整個 `context_asked`。裝置變少、放不下選的設定時，會先減少同時的人數(`seats` 比 `seats_asked` 小),減到 1 個還放不下才縮短 `context`;裝置回來後兩個都會自己恢復，這時 `context_back_at` 也適用於 `seats`。

## 換池子服務的模型(2026-12-20 起;`serve_change` 的 `code` 與 `missing` 在 1.10.1 之後才有)

`PUT /api/serve`(帶本機權杖，只在驅動上):body `{"model": "Qwen/Qwen3.8-27B"}`,名稱要是這一版清單裡有的(`GET /api/catalog`);使用者知道可能會因為記憶體停下、還是要換的話，再帶 `"anyway": true`。池子之後只服務這一個模型，取代現在服務的那一個或幾個;這裡不提供同時服務兩個。長度照使用者替這個模型選過的;沒選過就照清單裡它的 `context`。主機會先檢查，任何一項不過就什麼都不改，現在的模型照常跑:

| 拒絕的代碼 | 狀態碼 | 什麼時候，body 多帶什麼 |
| --- | --- | --- |
| `unknown_model` | 404 | 這一版的清單沒有這個模型。`available`:清單裡有的名稱 |
| `retired` | 409 | 這個模型已經退役：正在用它的池子照常，但不能再選它。`instead`:改用哪個模型 |
| `busy` | 409 | 有請求正在回答，或有批次在跑、在排隊。`requests`:現在正在回答的模型有幾個;`batches`:在跑或排隊的批次 id;等它們結束再試 |
| `not_downloaded` | 409 | 驅動自己有借出單位，卻還沒下載這個模型的檔。`download`:`POST /api/models/<name>/download`,下載完再試;池子裡的其他機器會同時下載，換過去時還沒下載完的會接著下載 |
| `does_not_fit` | 409 | 池子裡各台現在借出的放不下這個模型。`needs_gib`:模型的權重除以單位放模型時會用的九成，跟 `/api/catalog` 估一台機器放不放得下的算法一樣;`lent_gib`:這裡的單位加起來借出多少;`short_gib`:差多少。只有這台在借時，也會照主機停模型的規則比現在空著的記憶體，這時 `short_gib` 是還要多空出多少;只有這種拒絕會帶 `can_anyway: true`,同樣的請求加上 `"anyway": true` 就會照換：模型可能很快就停下，空間夠了會自己回來，等記憶體的這段時間不會換回原本的模型。這是載入前照清單的大小算的，所以過了這關的模型還是可能排不進去：見下面的 `went_back` |
| `not_driver` | 409 | 這台不是驅動;`driver`:驅動的名字 |
| `api_not_here` | 409 | 這台的位址上沒有池子的 API;`why`:`not_told`、`driver_older`、`off` 或 `port_taken` |

接受時回 202 `{"model": "Qwen/Qwen3.8-27B", "was": "Qwen/Qwen4-35B-A3B", "restarting": true}`。主機把模型寫進設定的 `[front]`(`model` 和 `layers`;主人替別的模型選過的 `--context-of` 會留著，等那個模型再被服務時用),然後重開前台;模型載入的那幾分鐘，聊天沒有模型可用，跟主機剛啟動時一樣。要換的模型如果已經是唯一在服務的，回 200 `{"model": …, "was": …, "restarting": false}`,什麼都不改。

換的進度在 `GET /api/status` 的 `serve_change`,留到下一次換為止:

```json
{"to": "Qwen/Qwen3.8-27B", "from": "Qwen/Qwen4-35B-A3B", "state": "loading", "at": 1766190000.0, "why": null, "code": null, "missing": null}
```

- `state`:`loading`(前台已為新模型重開)、`served`(已經排好、開始接請求),或 `went_back`(排不進去：主機把原本的模型寫回去，並為它重開前台;`why` 是前台說的原因，例如「does not fit however it is cut」,照前台寫的英文;如果是記憶體不夠，前面會先說哪個裝置要再多借多少，`missing` 是同一件事的位元組數，格式和池子狀態裡模型的 `missing` 一樣;不是這個原因就是 null。`code` 是原因的種類:`no_room`(記憶體不夠，差多少看 `missing`)、`cannot`(前台說服務不了，原因看 `why`)、`timeout`(30 分鐘內沒排好)、`starts`(主機重開太多次))。前台說它服務不了這個模型、而且之後 5 分鐘都沒排好(還沒等到每台機器回來就先排，可能先失敗、之後才排得進去),或是 30 分鐘內一直沒排好，或是載入時主機自己又啟動了三次，主機就會退回去。
- `waiting`:只有新模型還在載入、又因為主人的記憶體停著時才有：為什麼停、還要多空出多少、什麼時候再看，格式和池子狀態裡的 `aside` 一樣。帶 `"anyway": true` 換的，這樣等的時間不會算進放棄的時限，主機或電腦重開後也一樣;如果是別的原因排不好，上面的時限照算。
- 還在 `loading` 時，隨時可以用 `PUT /api/serve` 換回原本的模型(`from`),不看空著多少記憶體。
- 主人沒替它選過長度的模型，用清單裡它的 `context`(1.10.1 之後);裝置放不下時，用放得下的最長的那一檔(host.md)。

## 更新這台機器(1.12)

`POST /api/update`(帶本機權杖，每台機器都可以，不管有沒有加入池子):body `{}`。只更新這一台，更新到主人的簽章所認的最新版。請求裡不能指定版本、位址或路徑，body 有任何東西就拒絕，也不能用它換回舊版。接受時回 202 `{"started": true, "update": {…}}`，接著在背景進行。

| 拒絕的代碼 | 狀態碼 | 什麼時候，body 多帶什麼 |
| --- | --- | --- |
| `bad_request` | 400 | body 不是 `{}` |
| `busy` | 409 | 這台有指令工作或批次在跑、在排隊。`jobs`:有幾個；`batches`:批次的 id。正在回答問題不會拒絕，更新會等它答完 |
| `updating` | 409 | 已經在更新，或新版還在看守期，或正等著重新開機 |
| `not_begun` | 500 | 沒辦法開始；原因在這台的紀錄檔 |
| `not_built` | 501 | 這台不能從網頁更新，請用 `fjotur upgrade` |

從這時到新版跑起來為止，這台不會開始新的指令工作；如果工作服務在這台，其他機器也不會開始。工作會留在隊伍裡，並寫明這台正在更新。更新失敗的話，馬上恢復。

進度在 `GET /api/status` 的 `update`:`{"state": "fetching", "version": "1.13.0", "done_bytes": 1048576, "total_bytes": 9437184}`。`version` 是要換到的那一版。主機說不出來時，不會有這個欄位。

| `state` | 意思 | 多附什麼 |
| --- | --- | --- |
| `current` | 這台已經是最新版 | |
| `available` | 有新版，還沒按 | |
| `fetching` | 正在下載和核對 | `done_bytes`、`total_bytes` |
| `checking` | 正在旁邊試跑 | |
| `waiting` | 準備好了，等手上的工作做完 | |
| `restarting` | 正在停舊的、開新的。網頁會有幾秒到一分鐘連不上，之後自己重連，不是失敗 | |
| `watching` | 新版在跑了，會看守十分鐘 | |
| `updated` | 換好了 | `from` |
| `failed` | 沒換成，還是原本的版本在跑 | `code`、`short_bytes` |
| `restart_computer` | 舊的不肯結束，重新開機就會換好 | |
| `repair` | 換不過去，也換不回來 | `code` |

`code`:`no_room`(磁碟空間不夠，還差 `short_bytes`)、`not_fetched`(下載不完)、`not_ours`(簽章或雜湊不對)、`withdrawn`(這段時間那一版被撤回了)、`cannot_run`(試跑沒過)、`did_not_start`(起不來)、`kept_ending`(看守期間結束了三次)、`cut_short`(一直被斷電打斷)、`driver_first`(要先更新建立池子的那台)。回應裡不會有錯誤的原文，原文在這台的紀錄檔。

## 機器圖鑑的報告

`POST /api/catalog/report`(帶本機權杖,body `{}`):用池子跑一次標準測試,回要分享的報告。命令列 `fjotur catalog` 做同一件事、印出同一份 JSON。跑的時間是一題的時間(1.5B 幾秒,14B 在處理器上約一分鐘);請求在測試跑完才回來,網頁等它時顯示進行中。什麼都不會送出去,分享由使用者自己貼到 GitHub。

標準測試:池子現在服務的模型裡,有 `Qwen/Qwen2.5-14B-Instruct` 就測它,否則 `Qwen/Qwen2.5-1.5B-Instruct`;固定一段英文提問,溫度 0(整數引擎在每家硬體上寫出同一段字,所以大家的答案雜湊應該一樣),最多寫 256 個 token。跑的時候裝置照常讓出。

```json
{
  "format": 1,
  "fjotur": "1.2.0",
  "test": {"model": "Qwen/Qwen2.5-14B-Instruct", "revision": "3680d0ca4103", "temperature": 0, "max_tokens": 256,
           "prompt_sha256": "…"},
  "machines": 2,
  "devices": [
    {"device": 1, "kind": "mac", "model": "Apple M4 Pro", "memory_gb": 64, "threads": 14, "os": "macOS 26", "layers": [1, 30], "helper": false},
    {"device": 2, "kind": "nvidia", "model": "NVIDIA GeForce RTX 4070 Ti", "memory_gb": 12, "os": "Windows 11", "layers": [31, 48], "helper": false},
    {"device": 3, "kind": "cpu", "model": "12th Gen Intel(R) Core(TM) i7-12700K", "memory_gb": 32, "threads": 20, "os": "Windows 11", "layers": null, "helper": true}
  ],
  "speed": {"read_tokens_per_s": 100.0, "write_tokens_per_s": 25.0, "input_tokens": 40, "output_tokens": 256},
  "answer_sha256": "…"
}
```

- `devices`:參與這次測試的裝置,依主線的順序編號(`layers` 是它算的第幾層到第幾層),幫手(`helper: true`)在後面。**只有編號,沒有名字**:裝置與機器的名字常帶人名,不放。`kind` 是 `mac`、`nvidia`、`cpu`;`model`、`memory_gb`、`os` 在那台主機的版本比 1.3 舊時是 `null`。
- `speed`:讀提示與寫分開算(讀 = 提示的 token 數 ÷ 第一個字出來前的時間;寫 = 之後每個字)。
- `answer_sha256`:答案文字的 sha256;文字本身不在報告裡。溫度 0、同一個整數模型檔、同一版引擎時,在 Mac、NVIDIA 卡、x86 處理器、手機上都一樣(量過),所以圖鑑比對雜湊時也要比 `test.revision`(整數模型檔 sha256 的前 12 碼;分字器跟著模型一起釘住)與 `fjotur`(版本,含引擎)。
- 報告只從上面這些欄位組成,不含機器名稱、IP、Tailscale、金鑰、路徑、問過的任何東西(有測試守著)。

失敗時照一般的錯誤格式回 `{"error", "code", "next"}`:

| `code` | HTTP | 意思 |
| --- | --- | --- |
| `no_standard_model` | 409 | 池子沒服務 14B 也沒服務 1.5B;`next` 說加哪個 |
| `yielded` | 409 | 測試途中有裝置讓給主人或離開了;不送半份數字,`next` 說之後再跑 |
| `timeout` | 504 | 15 分鐘還沒跑完 |
| `failed` | 500 | 測試以失敗結束,或沒有跑完;`next` 說再跑一次 |
| `not_allowed`、`not_driver` | 403、409 | 這台的角色不能問模型 |

## 使用統計

第一次打開網頁時先問要不要分享使用統計,回答之前什麼都不送;收的內容改了,`version` 加一,網頁就再問一次。

| 介面 | 內容 |
| --- | --- |
| `GET /api/usage` | `{"version": 1, "choice": "unasked" \| "share" \| "no", "chosen_version": 1 \| null, "preview": [<報告>], "sent": [{"at": <Unix 秒>, "report": <報告>}]}` |
| `PUT /api/usage`(帶權杖) | `{"choice": "share" \| "no", "version": <網頁給人看的那一版>}` → 同上 |

- `<報告>` 是 `{"topic": "pool" | "use" | "models" | "problems", "body": {…}}`,四種各只講一件事:`pool` 是幾台(`"1"` 或 `"2+"`)與粗的機器類別,`use` 是用了多久與這週用了多少的級距,`models` 是公開清單上的一個模型與它的速度級距,`problems` 是版本、作業系統種類與出錯的種類次數。不放機器名稱、編號、網路位址或任何內容。`preview` 由主機產生,是這台這週實際會送出的內容,網頁照原樣顯示,所以網頁上看到的就是會送出的。`sent` 是最近送出過的,新的在前。
- 選擇存在主機上(每次安裝一份,不是每個瀏覽器一份),跟著 `chosen_version`;`choice` 不是 `share`,或 `chosen_version` 不等於目前的 `version`,就什麼都不送。
- `PUT` 帶的 `version` 不是目前的版本時回 409 `stale_version`,網頁重讀之後再問。
- 主機沒有收件服務時(主機啟動時沒給 `usage_to`,這一版都是這樣),`GET` 與 `PUT /api/usage` 都照一般的路徑回 404 `not_found`,網頁就不問;`usage.json` 照舊記著選擇與這週的計數。收件服務、隱私說明與管理者總開關做好之後才給 `usage_to`。

## 我的紀錄

池子自己做過的事:等級、收藏、徽章、時間線(規則在產品文件「個人版的第一版」,那份不公開)。紀錄由驅動記,存在驅動的主機狀態裡(每次安裝一份),**只增不減**:機器離開、模型刪掉、主機重開,都不會讓任何一項變少。第一次啟動有紀錄的版本時,從現在的池子補上已經知道的(接過的機器、`since` 用狀態資料夾建立的時間)。等級與徽章的規則只在主機裡算,網頁照原樣畫。

`GET /api/record`:

```json
{
  "since": 1763424000,
  "level": {"level": 6, "reached": 9, "from": 9, "next": 10},
  "kinds": {"mac": 2, "nvidia": 1, "cpu": 1},
  "badges": [{"id": "combined", "at": 1763600000}, {"id": "mac_nvidia", "at": 1764300000}],
  "events": [
    {"at": 1763424000, "code": "installed"},
    {"at": 1763600000, "code": "machine_joined", "kind": "mac"},
    {"at": 1763600000, "code": "model_first", "model": "Qwen/Qwen2.5-14B-Instruct", "machines": 2},
    {"at": 1764750000, "code": "badge", "badge": "big_model", "model": "Qwen/Qwen3.5-122B-A10B", "machines": 3, "write_per_s": 9.1}
  ],
  "tokens_written": 312000
}
```

- `level`:`reached` 是達成的里程碑數,`from` 是這一級要的數,`next` 是下一級要的數。1.12 起沒有最高級，`next` 一定是數字;之前到第 10 級時是 `null`。
- `kinds`:接過的機器依種類(`mac`、`nvidia`、`cpu`)各幾台;一台有卡也有處理器的,兩種各算一次。
- `badges`:只列拿到的,依拿到的先後;`at` 是拿到的時間。
- `events`:舊的在前,每一筆是一個代號加上它的值,網頁翻成四種語言。`installed`;`machine_joined`(`kind`,一台有好幾種時寫最主要的:`nvidia`,其次 `mac`,再來 `cpu`;主機等機器說出自己有什麼裝置才記這一筆);`model_first`(第一次用這個模型寫完回答,`machines` 是幾台一起);`badge`(拿到徽章的那一個回答;`million` 沒有 `model`);1.12 起還有 `machine_left`(`kind` 跟 `machine_joined` 一樣；`months` 是它在池子裡待了幾個月，頭尾都算，不知道或中間離開過就不帶)。只是關機的不算離開；裝 1.12 時已經不在的，不會補這一筆。
- `write_per_s`:那個回答從第一個字到最後一個字的平均每秒 token 數，不含讀提示的時間。
- 紀錄裡**沒有機器名稱、網路位址或問過的內容**,只有種類、模型名稱與數字;算「接過幾台」要去重，主機存的是加鹽的名稱雜湊，鹽每次安裝各自隨機產生，不從介面回傳。它跟使用統計分開存、分開送(現在什麼都不送),兩邊沒有共用的欄位。
- 成員上回 409 `not_driver`,body 帶 `driver`;`supplier` 回 403 `not_allowed`;還沒做紀錄的主機照一般的路徑回 404 `not_found`,網頁就不顯示「紀錄」。

### 池子的名片(1.12)

`GET /api/record/card`,要帶網頁的權杖(它看得出哪幾個月在用這個池子，也有使用者取的名字;`/api/record` 兩樣都不說，照舊):

```json
{"card": {
  "name": "深夜食堂",
  "since_month": "2025-11",
  "this_month": "2026-12",
  "computers": [
    {"id": "8d2d1f9d3f941b62", "kind": "mac", "tier_gb": 32, "joined": "2025-11", "left": null, "model": "Apple M4 Pro"},
    {"id": "680bd37dafb228b2", "kind": "cpu", "tier_gb": 16, "joined": "2025-11", "left": "2026-09", "model": null}
  ],
  "memory_tier_gb": 32,
  "largest_model": "Qwen/Qwen4-35B-A3B",
  "tokens": 12000000,
  "level": {"level": 6, "reached": 9, "from": 9, "next": 10},
  "milestones": [{"id": "installed", "on": "2025-11"}, {"id": "tokens_10000", "on": null}],
  "rules": 2,
  "months": [{"month": "2025-11", "work": {"8d2d1f9d3f941b62": 5140000, "680bd37dafb228b2": 1200000}}],
  "backup_saved": "2026-12"
}}
```

- 月份都照驅動自己的時鐘與時區。`this_month` 是現在這個月，不一定在 `months` 裡。
- `months`:只列有做事的月份，舊的在前。`work` 是每台機器「拿著的層數 × 經過的 token 數」：讀進來的和寫出來的都算，池子還記得、不必重讀的不算。每個 token 只算一次，算給結果被採用的那台;中途停掉的回答，或換到別的機器接著寫的，各台照自己做的算。一個回答算在它結束(或離開那條線)的那個月。開始記錄的版本之前沒有月份，不用猜的補。
- `computers`:照加入的順序，離開的也在。`id` 是機器自己名字的加鹽代號，所以用同一個名字再加入的機器會接著原本的。`kind`:`nvidia`、`mac` 或 `cpu`;還沒說過的是 `null`。`left` 是主機看到它不再是成員的那個月;只是關機的不算離開。`model` 是那台機器現在說的型號(有顯示卡就是卡的，例如 `"Apple M4 Pro"`),不在的是 `null`;它不存進紀錄，也不在備份裡，看備份時回的名片(下面的 `look`)沒有這一欄。`tier_gb` 是它的記憶體(有顯示卡就是卡的)往下取到固定的大小，不知道是 `null`。
- `memory_tier_gb`:還在池子裡的那些的 `tier_gb` 加起來(32 和 12 是 44);都不知道時是 `null`。`tokens`:取到兩位數字。`largest_model`:回答過的最大的模型;不在程式自己的目錄裡時是 `null`。
- `level` 跟 `/api/record` 的相同,`rules` 是等級與里程碑照哪一版規則算的(1.12 起是 2)。`milestones`:每個達成的里程碑與月份：`installed`、`first_answer`、`badge_<代號>`,以及 `machines_<n>`、`models_<n>`、`months_<n>`、`tokens_<n>`。1.12 之前就寫到的 token 數沒有記日期,`on` 是 `null`。`months_<n>` 數的是有寫完回答的月份，中間沒用的月份不會扣掉什麼。
- `backup_saved`:上次把紀錄交出去存成檔案是哪個月(`GET /api/record/backup`,`fjotur record save` 也是用它),從沒存過是 `null`。主機只知道檔案交出去了，不知道有沒有人留著。這一欄只屬於這台機器：檔案裡沒有它，看備份時回的名片也沒有。
- `PUT /api/record/name`,內容 `{"name": "…"}`,替池子取名字;空的或 `null` 是拿掉。回新的名片。`bad_name`(400):超過 40 個字、有控制字元，或有看不見的字元。
- 紀錄的檔案在設定旁邊，`record.json`;每天第一次改之前的樣子另存在 `record-copy.json`。壞掉的紀錄改名成 `record-damaged-<時間>.json` 放在一旁，從那份副本接著記;沒有副本就原樣留著，兩條路徑都回 500 `failed`。回答問題從來不靠這些檔案。
- 它只留在驅動上：不送給其他機器，不進使用統計，也不送去任何地方。改由另一台當驅動時，那一台從頭開始自己的紀錄;原本的可以用備份帶過去。

### 把紀錄帶到新的驅動(1.12)

三個都要帶網頁的權杖。

- `GET /api/record/backup`:整份紀錄的 JSON，存成一個檔案。裡面沒有金鑰，也沒有問過的內容，但看得出哪幾個月在用這個池子。檔案裡不直接寫電腦的名字，但拿到檔案的人如果猜得到名字，可以對出是不是那一台。請把這個檔當成跟池子的紀錄一樣，只放在自己的地方。
- `POST /api/record/backup/look`,body 就是那個檔案：還沒改任何東西之前，先說裡面有什麼:`{"saved_at", "found": {"card", "level"}, "after": {"card", "level"}, "adds"}`。`found` 是檔案本身,`after` 是放回去之後這個池子的紀錄;檔案裡的都已經有了時,`adds` 是 `false`。
- `PUT /api/record/backup`,body 就是那個檔案：放回去，回新的名片。原本的紀錄留在旁邊,`record-before-restore.json`。
- 這台自己記的都留著，同一個月相加。同一份放兩次不會多算，新一點的那份只加上新的部分，帶去別台又帶回來也不會算兩次。用原本的名字加入的機器，會接著當原本的那一台。已經有名字的池子保留自己的名字。
- `bad_backup`(400):檔案不是備份、超過 1 MiB，或裡面有一處不對：這時整份都不收，紀錄維持原樣。比這一版新的備份格式也不收。
- 指令是 `fjotur record save [檔案]`(不會蓋掉別的檔案，只有自己讀得到)與 `fjotur record restore <檔案>`,後者先列出內容，再問要不要放回去。

## 對話的思考與讀提示

會先思考的模型(例如 Qwen3 系列、gpt-oss)先寫思考的字,再寫答案。對話頁把思考摺起來,答案開始寫時收成「想了 N 秒」;模型讀提示的那段時間畫面上沒有字,所以顯示讀到哪裡。輸入框上方有一行，從送出到答完一直寫著現在在做什麼：載入模型、讀提示(有進度條，速度穩定之後也寫還要多久)、思考、回答。主機還沒說任何事的時候，寫「等待回應」和已經等了多久：主機不會說一個請求正在排隊，所以排隊和讀第一段在那裡看起來一樣。

- **思考的字分開送(已做)。** 串流裡思考的字放在 `choices[0].delta.reasoning_content`,答案照舊放在 `content`(DeepSeek、vLLM、llama.cpp 的 OpenAI 相容介面都這樣送);不串流的回覆放在 `message.reasoning_content`,沒有思考就不帶這一欄。主機從模型的 tokenizer 認出它怎麼標思考:Qwen3、DeepSeek 一類是 `<think>` 與 `</think>`(模板自己開了標籤也算),gpt-oss 是 harmony 的頻道(`analysis` 是思考,`final` 是答案),Gemma 4 則是用 `<|channel>` 開一個頻道、在同一行寫上頻道的名字(`thought`)、再用 `<channel|>` 關掉(名字算標記的一部分;模型清單裡還沒有 Gemma 4)。標記與頻道記號都不送出;只認模型自己的單一記號,答案裡用文字寫出的 `</think>` 照樣是答案。答案照模型寫的原樣送,所以 `</think>` 後面的空行也在 `content` 的開頭(vLLM 也是這樣)。`usage.completion_tokens` 含思考的字;其中思考寫了幾個字(不含標記)在 `usage.completion_tokens_details.reasoning_tokens`,跟 OpenAI 一樣,沒有思考就不帶(2026-12-06 加的)。提示裡有幾個字是從前台留著的開頭接著讀、沒有重讀的,在 `usage.prompt_tokens_details.cached_tokens`(前台預設會留住答完的對話，放得下幾段就留幾段、最多 4 段,`--keep` 可以指定段數;是 0 時不帶;2026-12-06 加的)。assistant 訊息可以帶入口給的 `reasoning_content`,模型的寫法讀得到它時會照原樣放回對話裡(2026-12-06 起收)。
- **讀提示的進度(已做)。** 還沒寫出任何字之前,主機每讀完一段送一塊 `{"choices": [], "reading": {"done": 2000, "total": 4022}}`(位置數,跟其他塊一樣帶 `id`、`model`、`object`);`choices` 是空的,所以一般的 OpenAI 用戶端會略過它。讀完、開始寫字之後就不再送。串流開頭那塊 `role` 也等到第一個字才送,讀提示的這段時間裡只有 `reading`(沒有 `choices`),所以照「第一個帶 choices 的片段」計首字時間的工具(例如 vLLM 的 benchmark)量到的仍是真的首字。一段是 512 個位置(前端的 `--read-in`),所以提示不超過 512 時一塊都不會有;第一塊在讀完第一段時才來,不會先送 0,最後一段讀完就直接開始寫字,不另外送 `done` 等於 `total` 的那塊。只有主線上每台裝置的引擎分段讀與一趟讀完寫出的字完全相同時(整數引擎)才分段;主線上有浮點引擎(MLX、PyTorch、手機)時一趟讀完,不送進度。接著上一段對話繼續的工作,已經記著的部分算在 `done` 裡。交給幫手寫的、或邊猜邊寫的工作不送進度。
- **可以關掉思考(已做)。** 請求帶 `chat_template_kwargs: {"enable_thinking": false}` 時,模型不先思考(vLLM、SGLang 用的是同一個欄位);不帶就照模型自己的預設。這一欄只收 `enable_thinking`,值要是 true 或 false,其他的鍵回 400。要模型做它做不到的也回 400:叫一直思考的模型不要思考,或叫不思考的模型思考;叫不思考的模型不要思考則照常回答。`/api/pool` 的模型標 `thinking`:`"optional"` 表示可以關(模板關掉思考時給模型的字不同),`"always"` 表示關不掉(例如 gpt-oss),不標表示這個模型不思考。網頁只在 `"optional"` 時顯示開關。
- **可以指定想得多用力(已做)。** 請求可以帶 `reasoning_effort`(OpenAI 的欄位),值是這個模型的對話範本認得的字;不帶就照範本的預設。`/api/pool` 的模型把認得的字列在 `efforts`,由少到多(Muse Glimmer 1.5 是 `low`、`medium`、`high`、`xhigh`);沒有 `efforts` 的模型不能這樣指定。給別的字,或模型不收這個設定,都回 400。
- **可以指定想多久(1.12 起)。** 請求可以帶 `thinking_token_budget`(vLLM 的欄位；`/v1/chat/completions` 和 `/v1/responses` 都收)，也就是思考最多幾個 token。到了這個長度，Fjotur 會替模型結束思考：在思考的最後寫上「I have thought long enough. I will act on what I have decided now.」，模型再接著寫回答。`0` 是馬上結束思考;`-1` 是不設長度，由模型自己結束思考。null 或不給時也一樣，不設長度。其他的值回 400。Anthropic 格式(`/v1/messages`)的 `thinking.budget_tokens` 作用相同，只差一點：留給回答的不到 1,024 個 token、又不到 `max_tokens` 的八分之一時，當成沒給，因為沒有人指定時，工具常會自己送這樣的數字。長度大到在 `max_tokens` 之內留不下回答時，兩個欄位都當成沒有設長度。不會思考的模型、請求關掉思考時，或模型不是用單一記號結束思考(例如 gpt-oss)，兩個欄位都收下，但不起作用。
  - 思考是這樣被結束的，用量裡會說是在思考的第幾個 token:`usage.completion_tokens_details.thinking_ended_at`(`/v1/responses` 是 `usage.output_tokens_details`)。模型自己結束的就沒有這個欄位。替模型寫的那句話也算在 token 數裡。`finish_reason` 跟一般回答一樣。Anthropic 的格式沒有放這個的地方。
  - 有設長度的請求不會猜字加速，也只由一條線上的機器計算，所以一般聊天可能會變慢。帶工具的請求，在裝置能約束呼叫格式時，本來就是這樣寫的。
- 對話紀錄的「第一個字」從第一個思考的字算起,跟 vLLM 量首字時間的方式一樣;所以會思考的模型,第一個字來得跟不思考時一樣快,答案的第一個字則要等思考寫完。

## 主機留著的提問(`/api/asks`)

從這裡問的題目，問的人離開之後還會在驅動的主機裡繼續跑，答案也留著，之後再來拿。MCP 伺服器就是這樣問的([mcp.md](mcp.zh-TW.md)),成員的對話頁也是。五個請求都要帶本機權杖(`X-Fjotur-Token`);`X-Fjotur-Caller` 說是誰在問(1 到 64 個英文字母、數字、`.`、`_` 或 `-`;不帶就是 `owner`),每個呼叫者只看得到自己的。在成員上會經會合點交給驅動，回答都一樣。紀錄留 7 天，過期的在主機啟動時、以及開著時每小時刪掉。

| 介面 | 內容 |
| --- | --- |
| `POST /api/asks` | `{"model", "messages"}`,也可以用 `prompt`(一句問題，純文字)代替 `messages`;選填:`system`、`temperature`(預設 0)、`max_tokens`(預設沒有上限，寫到模型的長度為止，跟 `/v1/chat/completions` 一樣；1.11.3 以前是 1024)、`seed`、`thinking`(true 或 false)、`top_k`、`top_p`、`presence_penalty`、`frequency_penalty`、`kind`(`interactive`,預設，或 `batch`)。其他的鍵會被拒絕。→ `{"job_id": "ask-…", "state": "queued"}`,馬上回 |
| `GET /api/asks` | `{"jobs": [{"job_id", "state", "created_at", "model"}]}`,新的在前;`?state=` 只列那個狀態的 |
| `GET /api/asks/<id>` | `{"job_id", "state", "chars", "thinking_chars", "created_at", "error"}`,寫出字之後另有 `written_tokens`。`?wait=` 最多等這麼多秒(上限 60),等狀態改變。帶 `from_char` 與 `from_thought` 時另外回 `text` 與 `thinking`,也就是從那個字元之後寫出的內容，而且一有新的就不再等 |
| `GET /api/asks/<id>/result` | 回答，形狀跟 `ask_model` 給的一樣(mcp.md) |
| `DELETE /api/asks/<id>` | 取消，回的內容跟 `GET /api/asks/<id>` 一樣;已經寫出的留著,`result` 照樣拿得到 |

- `state`:`queued`、`running`、`done`、`failed`、`cancelled`,或 `lost`(跑到一半主機重開了)。`error` 平常是 null,失敗或 `lost` 時是 `{"code", "message"}`。
- 錯誤:400 `bad_request`;403 `not_allowed`(這台的角色不能問);404 `unknown_model`(在驅動上附 `available`)與 `not_found`(這個呼叫者沒有這一題);409 `not_finished`(還沒結束就拿 `result`)與 `not_driver`(這台沒有路可以到驅動);503 `driver_unreachable`;500 `failed`。失敗的那一題，拿 `result` 會回它失敗的原因;如果是池子當時沒空接，就是 503 `busy`,前台有說要等幾秒時,body 附 `retry_after`,標頭附 `Retry-After`。

## Anthropic 的 Messages 格式

前台的 LLM 入口在 OpenAI 的路徑旁邊,也收 Anthropic 的格式,讓 Claude Code 這類工具把池子的模型當成自己的模型用(程式在 `entry_anthropic.py`,每一欄怎麼處理寫在它開頭的說明)。

| 介面 | 內容 |
| --- | --- |
| `POST /v1/messages` | 一個請求,`stream: true` 時用事件串流回(`message_start`、每個區塊的 `content_block_start`/`_delta`/`_stop`、`message_delta`、`message_stop`;出錯時一定送 `error` 事件),否則整份回 |
| `POST /v1/messages/count_tokens` | 同樣的請求(不用 `max_tokens`)→ `{"input_tokens": N}`,是模型實際讀到的長度 |

- 路徑:查詢字串(Claude Code 送的 `?beta=true`)不看,`/v1/v1/messages` 與不帶 `/v1` 的 `/messages` 也收。請求最大 32 MB(`/v1/chat/completions` 是 4 MB,`/v1/responses` 是 32 MB),因為寫程式的工具每輪都把讀過的檔案與看過的圖片再送一次。
- 金鑰:`x-api-key: <金鑰>` 或 `Authorization: Bearer <金鑰>`。
- `model`:池子服務的模型名稱;只服務一個模型時,任何名字都由它回答(Claude Code 送的是 Claude 的名字)。
- usage:`input_tokens` 是提示減掉從留著的開頭接著讀、沒有重讀的字數(那部分是 `cache_read_input_tokens`),`cache_creation_input_tokens` 是 0,加起來剛好是提示的長度一次。
- 錯誤照 Anthropic 的樣子回 `{"type": "error", "error": {"type", "message"}}`;提示超過上下文時訊息是 Anthropic 的原文 `prompt is too long: N tokens > M maximum`;池子現在接不了工作時回 529 `overloaded_error`。
- 回覆裡多一欄 `tools_not_run`:請求裡由 Anthropic 那邊執行的工具(網路搜尋等),這裡沒有執行,列出名字。

用戶端中途離開時,前台停掉那份工作,包括還在讀長提示、一個字都沒寫的時候。串流超過 10 秒沒東西送時送一行 SSE 註解 `: keep-alive`;Anthropic 格式的串流等了一秒還沒有第一段時,先送出標頭與 `message_start`。chat completions 的串流(`stream: true`)還在排別的請求後面時，滿 10 秒就先開始：送出標頭和一行註解 `: waiting`，之後照上面送 `: keep-alive`。在那之前被拒絕的，有自己的狀態碼；之後才失敗的，是串流裡的一個事件 `data: {"error": …}`，沒有 `[DONE]`。沒開串流的整份回答，寫好之前什麼都不送；Ollama 格式的串流在第一段之前也一樣。寫程式的工具怎麼設定,`fjotur connect <工具>` 會印出來(見 app.md)。

## OpenAI 的 Responses 格式

前台也收 OpenAI 的 Responses 格式,這是 Codex CLI 唯一會講的格式，也是 n8n 的 OpenAI Chat Model 節點從 1.3 版起預設用的格式(「Use Responses API」;程式在 `entry_responses.py`,每一欄怎麼處理寫在它開頭的說明)。

2026-12-14 用 n8n 2.50.9 接真的池子(Qwen4-35B-A3B)試過:OpenAI 憑證的 Base URL 填 `http://<主控機>:47312/v1` 和入口的金鑰，模型用 ID 指定。Basic LLM Chain 經 Responses API、經 Chat Completions(關掉「Use Responses API」)、經 Ollama Chat Model 節點都答對;AI Agent 接 Calculator 工具時會呼叫它，算出正確的乘積。

| 介面 | 內容 |
| --- | --- |
| `POST /v1/responses` | 一個請求,`stream: true` 時用事件串流回(`response.created`、`response.in_progress`、每個項目的 `response.output_item.added`/`.done` 與中間的 `response.output_text.delta`、`response.reasoning_text.delta`、`response.function_call_arguments.delta`,最後是 `response.completed` 或 `response.incomplete`;每個事件都有 `sequence_number`),否則整份回 |
| `POST /v1/responses/input_tokens` | 同樣的請求 → `{"object": "response.input_tokens", "input_tokens": N}`,連工具一起算 |

- 這裡不保存回應:`store` 收下但不影響什麼;`previous_response_id`、`conversation`、`background` 需要存著的回應，所以拒絕。用戶端每次送完整的對話(Codex 就是這樣)。
- `input`:一段文字(使用者說的),或項目：訊息(`system` 與 `developer` 都當成系統提示，照出現的位置)、`function_call`、`function_call_output`、`reasoning`(交回來的思考，接在下一個回答前面)。圖片與檔案模型讀不了，會在文字裡註明那裡有一張圖或一個檔案。
- `tools`:`function`,以及 `namespace`(一組 function)。namespace 裡的工具對模型列成 `<群組>.<名字>`,模型呼叫時再拆回 `name` 與 `namespace` 兩欄。`web_search` 這類 OpenAI 自己的工具不給模型，名字列在回覆的 `tools_not_run`;`custom`(用自由文字呼叫的)工具目前拒絕。
- `reasoning.effort` 是 low 以上時，讓能思考的模型思考;沒給、`none` 或 `minimal` 時不思考。思考的內容用 `reasoning` 項目回(`reasoning_text`),不是摘要。
- usage:`input_tokens` 是整個提示,`input_tokens_details.cached_tokens` 是沒有重讀的部分(Codex 把輸入加輸出當成對話長度來決定何時壓縮，所以提示不能少報)。
- 錯誤照 OpenAI 的樣子回 `{"error": {"message", "type", "param", "code"}}`。提示超過上下文時 `code` 是 `context_length_exceeded`;池子現在接不了工作或回答中途斷掉時是 `server_is_overloaded`:整份回是 503,用戶端會再試;串流裡是 `response.failed`,Codex 讀成模型滿了，就停下來。在等模型載入時就先開始的串流(先送 `: warming` 註解行),之後被拒也是 `response.failed`,前面沒有 `response.created`:那裡如果送 `error` 事件,Codex 會當成串流斷掉，再試五次，最後只說串流斷了。碰到 `context_length_exceeded` 時,Codex 會說對話超過了上下文。等過之後還是沒有機器放得下的對話(OpenAI 格式的 `no_room`),在這裡也回 `context_length_exceeded`(整份回是 400),訊息裡寫著機器說的原因：再問一次還是會失敗，開新對話或清掉前面的紀錄才有用;Codex 顯示的是它自己的一句話，不是訊息本身。

## Ollama 的格式

同一個入口也收 Ollama 的格式,讓 Open WebUI、n8n 這類原本接本機 Ollama 的工具直接用池子的模型(程式在 `entry_ollama.py`,每一欄怎麼處理寫在它開頭的說明)。工具裡的位址填入口本身(例如 `http://127.0.0.1:47312`,不加 `/v1`)。

| 介面 | 內容 |
| --- | --- |
| `POST /api/chat` | 一段對話;預設一行一個 JSON 串流回(`application/x-ndjson`),最後一行 `done: true`,帶字數與花的時間;`stream: false` 整份回 |
| `POST /api/generate` | 一段提示(加 `system`),回法同上,文字在 `response` |
| `GET /api/tags`、`GET /api/ps` | 池子服務的模型,名字是 `<模型>:latest`;`/api/ps` 多帶 `context_length` |
| `POST /api/show` | 一個模型:能不能用工具、會不會思考、上下文多長 |
| `GET /api/version` | 這些回答照的 Ollama API 版本 |

- 金鑰：一定要帶 `Authorization: Bearer <金鑰>`,跟其他格式一樣;真的 Ollama 不用金鑰，所以沒地方填金鑰的工具接不上。Open WebUI 的 Ollama 連線有「金鑰」欄位,n8n 的 Ollama 憑證有「API Key」欄位，都會送 Bearer。
- `model`:帶不帶 `:latest` 都收;只服務一個模型時，任何名字都由它回答。
- 不做的：拉模型、建模型、複製、刪除、嵌入(`/api/pull`、`/api/create`、`/api/embed` 等)回 501;`format`(要答案照 JSON 或格式)、`raw`、`suffix`、舊回答的 `context`,以及這裡沒有的抽字方式(`mirostat`、`min_p`、不是 1 的 `repeat_penalty`)回 400,不默默忽略。
- 不影響答案的照收不理:`keep_alive`、`num_ctx`、`num_gpu`、`num_thread` 這類 Ollama 自己怎麼跑模型的選項。模型能放多長是池子定的，提示太長就拒絕(Ollama 會默默切掉開頭)。
- `temperature` 沒給時是 Ollama 的 0.8;`num_predict` 沒給或小於 0 時寫到上下文用完。`think: true` 要會思考的模型先想，想的內容在 `message.thinking`。
- 圖片模型讀不到，訊息裡寫「這裡有一張圖」。工具呼叫照 Ollama 的樣子回(`arguments` 是物件)。
- 只要求載入模型的空請求，馬上回 `done_reason: "load"`。
- 錯誤照 Ollama 的樣子回 `{"error": "…"}`。回答中途斷掉(機器走了)時，整份回的是 503;串流的最後一行是 `{"error": …}`,沒有 `done` 那行，而且連線直接關掉、不送分塊結尾。Open WebUI 看到沒有 `message` 的一行會當成回答結束，只靠這行的話使用者會把半個答案當成完整的;連線沒正常結束，它就會在半個答案後面顯示錯誤(2026-12-09 用 Open WebUI 0.14.0 實際斷過確認)。

## 批次

一批是很多份同樣的工作:同一段指示、同一個模型,每份一份文件或一列資料。只在排版的那台(driver)上有;別台的主機回 409 `not_driver`,body 帶 `driver`。主機這一側的設計寫在 batch.md(不公開)。

**交一批:`POST /api/batches`**(要本機權杖;一次最多 256 MB)

```json
{"model": "Qwen/Qwen2.5-1.5B-Instruct",
 "instruction": "抽出甲方、金額、到期日",
 "shape": {"kind": "fields", "names": ["甲方", "金額", "到期日"]},
 "files": [{"name": "合約.pdf", "data": "<base64>"}],
 "trial": true, "chosen": [0, 5, 9], "start_at": 1765000000, "settings": {"max_tokens": 512, "temperature": 0}}
```

- `shape`:`{"kind": "text"}`(每份一段文字)或 `{"kind": "fields", "names": [...]}`(固定的欄位)。
- `files`:檔案原樣交給主機,主機讀出文字。`.txt`、`.md`、`.pdf`、`.docx` 一個檔一份;`.csv`、`.xlsx`(第一張表)一列一份,第一列當欄名。讀不出的(掃描的 PDF、不支援的格式、編碼不對)整個檔是一份 `unreadable`,原因寫在 `reason`;超過 50 MB 的檔案不會打開,也是這樣。一批最多 10,000 份,超過就拒絕。
- `trial: true`:只做 3 份;回的進度多一個 `trial_of`:那些檔案總共有幾份(`counts.total` 是 3)。`chosen` 是要試的那幾份的序號(全部的份裡從 0 數,最多 3 個,要讀得出來);不給就挑第一份、中間一份、最後一份。之後交整批時,指示、欄位、模型、設定都沒改的那幾份,直接沿用試做的結果(結果頁算在裡面,所以開始的按鈕可以寫「開始其餘 N 份」)。
- `start_at`:最早開始的時間(1970 起的秒數,UTC);不給就是現在。之前狀態是 `scheduled`。
- `destination`:可以不給,不給就是 `{"scope": "own"}`:交進來那一刻池子裡的機器(池子只會把內容給主人的機器;別人借進來的機器本來就不會拿到)。`{"scope": "named", "machines": ["mini", "pc"]}`:只在點名的這幾台,每一台都要是池子裡的。可以去的機器在交進來時記下,之後才加入池子的機器不會拿到這一批;一條線(或幫手)經過名單外的機器時,那一份就等,不會放寬。其他的 scope(陌生人、遠端證明)還不開,一律 400。
- `intent`:可以不給。畫出卡(或確認的畫面)時產生的一個字串(1 到 128 個字);同一個呼叫者帶同一個 `intent` 再交一次(按兩次、斷線重送),拿回的是第一次建的那一批,不會多建一批。要「再跑一次」就換一個新的。
- `settings`:可以不給。`max_tokens` 預設文字 1,024、欄位 512;一直思考的模型(`thinking: "always"`)預設 4,096。欄位的工作在模型可以關思考時自動關掉。`temperature` 預設 0,也可以給 `seed`;其他的鍵會被拒絕。
- 每份在交進來時就跟前端數過長度:提示加上留給回答的字數超過模型的上下文,那份是 `too_long`,`reason` 寫兩個數字。前端剛好不在時不先標,輪到它時前端照樣會拒。
- 回這一批的進度(見下)。錯誤:400 `bad_request`(原因在 `error`)、404 `unknown_model`(帶 `available`)。

**看:**

- `GET /api/batches`:這個呼叫者的每一批,最新的在前,每一項跟下面的進度一樣。
- `GET /api/batches/{id}`:進度。

```json
{"id": "batch_…", "model": "…", "instruction": "…", "shape": {…}, "settings": {…}, "source": "web" | "openai",
 "trial": false, "created_at": 1765000000.0, "start_at": …, "expires_at": null, "ended_at": null,
 "state": "scheduled" | "running" | "waiting_for" | "done" | "cancelled" | "expired",
 "counts": {"total": 476, "done": 120, "failed": 2, "waiting": 350, "running": 4, "unreadable": 0, "too_long": 0},
 "held": {"pc": "taken back by its owner"},
 "waiting_for": {"pc": "taken back by its owner"},
 "machines": ["pc.card", "mbp.cpu"],
 "yielded": 3, "rate_per_minute": 42.5, "eta_s": 494}
```

- `plan`、`approval`:這一批照的計畫與開始它的核准(見 work-ledger.md,不公開);2026-12-04 之前建的批次是 null。
- `weights`(2026-12-15):這一批用的是哪一份權重，照這個版本釘住的寫：有整數模型檔的寫 `whole:` 加上它的 SHA-256,沒有的寫 `files:` 加上對原始權重檔清單算的 SHA-256;計畫的 `spec.method` 也會記下它，所以同一個名字的模型換過檔案，就是另一份計畫，試做的結果也不會沿用過去。不知道權重時是 null(這個版本沒有釘住、或沒有釘任何權重檔的模型，或加這一欄之前建的批次),這種計畫的內容跟以前一樣。
- `missing`(2026-12-16):只在狀態是 `waiting_for`、而且鍵是 `pool` 的時候才有，說的是怎樣才放得下這個模型，跟池子的模型資料說的一樣:`{"lend_more": {"pc.card": 位元組}, "units": {"pc.card": {"machine": "pc", "display_name": "PC" | null, "kind": "nvidia" | "mac" | "cpu" | null}}, "another_machine": 位元組 | null}`,也就是各單位還要再借出多少，或是要一台池子外的機器帶來多少。`units`(2026-12-17)替 `lend_more` 裡的每個單位(只有這些)附上畫面用自己的話稱呼它所需要的東西：它在哪台機器、機器主人替這台機器取的顯示名稱(照主機收名字的規則:1 到 40 個字，沒有控制字元;沒取過或不符合這個規則就是 null),以及這個單位是哪一類(看不出來就是 null);機器的其他資料一概不給。前台啟動後，各機器的主機還沒回報之前(大約一分鐘),顯示名稱和種類都是 null,之後的進度就會帶上。顯示名稱會被讀這批的每個團隊成員看到：主人如果把人名取進去(例如「小明的 PC」),團隊成員就看得到這個名字。這是主人自己打的字，畫面一律當純文字顯示，不要當成標記，也不要放進連結或屬性裡。它不含任何批次的內容。前台沒算出來時就沒有這個欄位。
- `state`:`waiting_for` 是「沒有任何一台能做」,這時有 `waiting_for`(哪幾台、為什麼;排不出版面時鍵是 `pool`;前端連不上時——例如主機或前端正在重新啟動——鍵是 `front`;線或幫手經過這一批不能去的機器、要等能去的那幾台排出線時,鍵是 `destination`),沒有 `eta_s`。還有機器在做、只是少了一台時是 `running`,`held` 寫被主人拿回的那幾台(「PC 已讓出,mini 繼續處理」),照池子當下的狀態,不必等到有一份被打斷。
- `machines`:最近一分鐘真的做完過的裝置,被主人拿回的機器不算在內。慢的機器只在「交給它整批會比較早做完」時才分到,所以不會每台都出現,畫面不寫「每台都在做」。
- `yielded`:因為機器讓出、前端重新部署而重排的次數(那幾份從頭再做,不算失敗)。
- `rate_per_minute`、`eta_s`:只看現在這組機器最近幾分鐘做完的;機器多了或少了就重新數,數夠之前是 null 或沒有。
- `GET /api/batches/{id}/results`:`{"pieces": [{"n", "place", "state", "value", "code", "reason", "machines", "usage"}]}`,每份照順序。`usage`(2026-12-15)是算這一份花了多少:`{"prompt_tokens", "completion_tokens", "seconds"}`,前兩個是入口算的讀與寫的字數(入口沒說時是 null),`seconds` 是從送到入口到拿到回答的秒數(在前台等座位的時間也算在裡面，所以不只是運算的時間),用的是不會因系統校時而跳動的時鐘。入口拒絕的那份、沿用試做結果的那份(只算了一次，記在試做那裡)、加這一欄之前存的結果，都是 null;做到一半被打斷(機器被拿回、前台重新啟動)而白做的，不算進來。一批的進度也會帶這一批的加總，不含任何內容:`usage: {prompt_tokens, completion_tokens, seconds, pieces}`,只加在這一批裡算的、有 `usage` 的那幾份(`pieces` 是有幾份):每一批算自己算過的，不管最後哪個答案算數;在後來的批次裡重做的那份，兩批各算自己那一次，不會重複算。`place` 是來源(「list.csv, row 3」「合約.pdf」,有幾頁沒字時也寫在這裡);`state` 是 `waiting`、`done`、`failed`、`unreadable`、`too_long`;`value` 是文字或欄位的物件(沒找到的欄位是 null)。沒做成的那份有 `code`,是固定的代號,網頁照它用自己的話說;`reason` 是英文的原句,給紀錄用,不會引用模型的回答。代號:
  - `no_field`:欄位全部是 null(沒有找到任何一個欄位)
  - `not_json`、`not_object`:回答不是一個 JSON 物件
  - `wrong_fields`:欄位不是要的那幾個(缺了或多了)
  - `not_one_value`:某個欄位是清單或物件,不是一個值
  - `empty`:回答是空的(文字)
  - `cut_off`:寫到上限還沒寫完
  - `thought_out`(2026-12-16):模型還在思考、還沒開始回答，字數上限就用完了;`reason` 會說要調高 `max_tokens`,會思考的模型至少 4,096(沒設 `max_tokens` 時，批次給這種模型的就是這個數)
  - `refused`:前端拒絕了這份(例如提示太長而事先沒數到)
  - `unreadable`:檔案讀不出文字;`too_long`:提示加上留給回答的字數超過上下文
  - `pool_error`:池子本身出錯三次;`bad_request`:這份的請求送不出去
- `GET /api/batches/{id}/export`:檔案下載。用一般的連結下載時帶不了標頭,所以這一個可以把本機權杖放在網址裡:`/api/batches/{id}/export?token=<權杖>`;其他路徑還是要標頭。欄位是 CSV(UTF-8 帶 BOM,Excel 直接開;欄是 source、state、每個欄位、why),文字是 JSON Lines(每行 `{source, state, text, why, plan}`)。

**改:**

- `POST /api/batches/{id}/retry`:失敗的那幾份(`{"pieces": [3, 7]}` 可以不給,不給就是全部失敗的)。
  - **照原樣重做**(不帶 `instruction`):同一個做法、新的一次嘗試,留在這一批。回進度。不帶 `pieces` 時只重做失敗的份。在 `pieces` 指名已經做完的份(2026-12-16):如果它的設定每次會重新抽答案(`temperature` 大於 0,而且沒有 `seed`),就重做;否則回 400 `same_answer`,因為同一個指示、設定與權重會得到一樣的答案，這時做完的份有欄位沒找到、想再找一次，要換個做法。
  - **換個做法**(`{"instruction": "…", "draft": true}`):不馬上重做,回一份計畫草稿 `{plan, replaces, spec_hash, items: [{n, place, code}], diff: {instruction: [舊, 新]}}`。改了指示就是另一份計畫,要另外按開始:`POST /api/plans/{plan}/start`,body `{"intent": "…"}`(可以不給;同一個 intent 再按一次拿回同一批)。開始後建一批新的,只含那幾份,`plan.replaces` 指回原本的計畫。草稿接在做草稿當下算數的答案後面：如果之後已經有別的計畫重做過那幾份，再按開始會回 400 `bad_request`(請從現在算數的答案重新做草稿),所以兩份草稿不會從同一個答案分岔出去。不帶 `pieces` 時拿失敗的份;帶 `pieces` 時，指名的份裡已經做完、但有欄位沒找到(null)的，也一起拿(欄位的工作,2026-12-16)。
  - 帶 `instruction` 卻不帶 `draft` 的回 400(改了指示就是另一份計畫,要用草稿)。
- `GET /api/plans/{plan}`:一份計畫:`{id, spec_hash, spec, labels, proposed_by, replaces, state, at}`(`state`:proposed、approved、superseded)。
- **接續的批次併回原本那一批**:原本那一批的 `results` 與 `export` 每份給「最後的狀態」(跟著換做法重做的那一批追下去),每份多 `plan`(哪一份計畫做的)與 `batch`(在哪一批做的);匯出的 CSV 最後多一欄 `plan`,JSON Lines 每行也有 `plan`。`counts` 也照接上去之後算(原本失敗、後來做完的算做完)。原本那一批多一個 `continued_by: [批次…]`。哪一個答案算數(2026-12-16):後來的答案找到的欄位一樣多或更多，才取代前一個(失敗算沒找到;文字做完算找到一個),所以重做永遠不會把已經找到的弄丟;重做還沒回來時，做完的答案留著。每一份都說有幾個答案 `tries`,現在用的是第幾個 `used`(從 1 算),畫面就能說「用的是重試前的答案」;每個答案都留在紀錄裡。
- `POST /api/batches/{id}/cancel`:不再送新的,正在做的停掉;做完的留著,可以匯出。回進度。
- `DELETE /api/batches/{id}`：刪掉這一批、每一件的內容和結果。但不是全部都會刪掉：
  - 計畫和核准紀錄會留著，沒有期限。裡面有指示全文、欄位名稱、檔名（以及每一件是檔案裡的哪一列或哪一段），還有是誰交的。`GET /api/plans/{plan}` 還是讀得到計畫。從這一批擬了新做法（`retry` 帶 `draft`）但沒有開始的，那份計畫和它的指示也會留著。只有交件的那個呼叫者能查到自己的計畫，資料庫也只有第一台電腦上執行 Fjotur 的那個帳號讀得到，別的呼叫者讀不到。
  - 試做和後續的批次都各是一批，刪掉其中一批，其他的還在。
  - 用 `/v1/files` 上傳的檔案，從上傳起留 7 天，或等到用 `DELETE /v1/files/{id}` 刪掉。
  - 刪掉的內容可能還留在資料庫的檔案裡（檔名以 `batches.db` 開頭的那幾個），直到被別的資料蓋過。

  之後的版本會修正。在那之前，要全部清掉只能移除那幾個檔案，所有批次都會一起不見，包括你還要的，所以請先匯出要留的結果。[出問題時](when-it-fails.zh-TW.md#運算池還有工作在跑等做完再換模型)的第 3 步，寫了怎麼停掉 Fjotur、把檔案搬走、再啟動；做完再把搬走的檔案刪掉。

**欄位的規則**:單一欄位是 null 照存、匯出是空格、不算失敗;全部欄位都是 null 那份才算失敗,原因是 `none of the fields was found`。回答不是一個 JSON 物件、欄位不對、寫到上限還沒寫完,都算失敗,原因寫明。

**保存:** 一批從結束起保存 30 天,試做 7 天,然後刪掉。刪的方式跟 `DELETE` 一樣，上面說會留著的也會留著。

### 指令的批次(`kind: "command"`)

`fjotur run` 交的一批指令工作,也在 `GET /api/batches` 的清單裡(跟問模型的批次排在一起,最新的在前)。每一批都有 `kind`:問模型的是 `"ask"`,指令的是 `"command"`。指令的批次 id 是 `run-<12 碼>`。只在跑指令工作的那台(driver)上有。

- `GET /api/batches/run-…`:

```json
{"id": "run-b801ad3580d1", "kind": "command", "state": "waiting" | "running" | "done" | "cancelled",
 "counts": {"total": 4, "waiting": 0, "running": 0, "done": 4, "failed": 0, "cancelled": 0},
 "created_at": 1765000000.0, "ended_at": 1765000002.0, "machines": ["mini"], "waiting_for": ["waiting for 6 GiB …"],
 "plan": {"command": ["study-count", "{each}", "{out:result}"], "workdir": "in/code/experiments/e1",
          "code_sha256": "…", "python": "3.12", "project": "in/code", "lock_sha256": "…",
          "resources": {"threads": 1, "memory_gib": 1, "max_minutes": 60},
          "platforms": ["macos-arm64", "linux-x86_64"], "same_conditions": false, "outputs": {"result": true}}}
```

  - `plan` 是核准的那份做法:每份做什麼是**指令樣板**(`{each}` 是那一份的檔案,`{out:名字}` 是它的輸出),不是給模型的指示。`platforms` 是 null 時只在 driver 那台跑;`same_conditions` 是同一輪比較(每份照第一份的平台、處理器、執行緒、環境)。`outputs` 是名字對「是不是資料夾」。
  - `machines`:現在有份在跑的機器。`waiting_for`:等著的那幾份為什麼還沒開始(英文原句,給紀錄用)。
- `GET /api/batches/run-…/results`:`{"pieces": [...]}`,每份:

```json
{"n": 1, "key": "run-b801ad3580d1-0001", "label": "data/s1.txt", "state": "waiting" | "running" | "done" | "failed" | "cancelled",
 "code": null, "reason": null, "machines": ["mini"],
 "attempts": [{"machine": "mini", "started": 1765000000.1, "ended": 1765000002.0, "end": "done"}],
 "peak_memory_gib": 0.1,
 "outputs": [{"name": "result", "bytes": 24, "sha256": "…", "directory": true, "where": "mini", "keep_until": null}]}
```

  - `label`:那一份從哪裡來(`--each` 對到的檔案,從交件的資料夾算);只有一份的批次是 `"1"`。
  - `code`(只在 `failed`):`exit`(指令的結束碼不是 0)、`timeout`、`memory`(超過給的記憶體,又遇到機器要回記憶體而被停;或因記憶體被停了四次)、`output_too_large`、`input_mismatch`(輸入的雜湊不對,例如交出去之後檔案被改了)、`environment`(環境建不起來)、`cannot_meet`(條件做不到)、`device_lost`(機器一再失聯)、`runner`、`refused`(這個呼叫者不能交指令工作,或這份工作不合規定)、`unknown`(`effects: external` 的工作在指令開始之後被打斷:不知道它做了什麼,所以不會自己重跑)。`reason` 是英文的原句。
  - `attempts`:每一次嘗試在哪台、什麼時候、怎麼結束(`done`、`failed`、`yielded`(主人拿回機器,不算)、`device lost`、`cancelled`、`busy`、`memory`(機器要回記憶體)、`runner stopped`(工作服務停下或重開))。
  - `outputs`:輸出放在哪一台(`where`)、多大。`keep_until` 現在都是 null:還沒有保存期限,留到刪掉為止。拿回來用終端機的 `fjotur get <批次>`。
- `POST /api/batches/run-…/cancel`:還沒做完的都取消,回進度。
- 重做、匯出、刪除還不接受指令的批次:回 400 `bad_request`。

### OpenAI 批次 API

腳本照 OpenAI 的批次 API 交,網址就是入口(`/v1`),金鑰是入口的金鑰:`POST /v1/files`(`purpose=batch`)、`POST /v1/batches`、`GET /v1/batches/{id}`、`POST /v1/batches/{id}/cancel`、`GET /v1/batches`、`GET /v1/files`、`GET /v1/files/{id}`、`GET /v1/files/{id}/content`、`DELETE /v1/files/{id}`。一個檔案最大 200 MB,一批最多 50,000 個請求。用 OpenAI 自己的 Python 套件(3.63)測過上傳、建立、查、取消、下載結果檔與錯誤檔。跟 OpenAI 不同的地方:檔案的某一行不對時,建立就回 400 並說是第幾行(OpenAI 是先收下再在 `validating` 失敗);一批的請求都要是同一個模型;`completion_window` 只收 `24h`,到期真的會到期(做完的留著)。它交進來的批次也在 `/api/batches` 看得到(`source: "openai"`),進度與結果一樣;每份是一個完整的請求,原樣送、原樣存。

### 批次合約

這台機器上拿著批次權杖的程式，在 fjotur 一版換過一版時能一直依靠的東西(2026-12-15)。`/api/batches`、`/api/plans` 與 `/api/models` 底下的每個回應都帶著標頭 `X-Fjotur-Batch-API`,寫的是主版本與次版本，現在是 `2.0`。只有這裡答應的東西改掉或拿掉時，主版本才會往上加;程式看到不是為它寫的主版本，就停下來說明，不要自己猜。加了東西時次版本往上加(1.1,2026-12-16:`GET /api/models`;1.2,同一天：進度的 `missing`、結果的 `tries` 與 `used`、`same_answer`;1.3,同一天：代號 `thought_out`;1.4,2026-12-17:`missing` 裡的 `units`;2.0,2026-12-25:`GET /api/models` 跟其他的讀取一樣要權杖),為舊版本寫的程式照舊繼續。

- **路徑與方法:**`POST /api/batches`、`GET /api/batches`、`GET /api/batches/{id}`、`GET /api/batches/{id}/results`、`GET /api/batches/{id}/export`(權杖放在標頭，不走連結)、`POST /api/batches/{id}/cancel`、`POST /api/batches/{id}/retry`、`GET /api/plans/{plan}`、`POST /api/plans/{plan}/start`;內容照上面寫的。從 1.1 起還有 `GET /api/models`:池子在服務的模型，名字跟 `unknown_model` 拒絕時 `available` 列的一樣，每個附上載入的狀態:`{"models": [{"id": "Qwen/Qwen2.5-1.5B-Instruct", "state": "cold" | "warming" | "warm" | null}]}`(前台還沒回報時是 null)。它不說任何機器的事;不是驅動的機器回 409 `not_driver`。
- **權杖與名字:** 權杖放在 `X-Fjotur-Token`,從 `secrets/batches-token.json` 讀;替誰交的寫在 `X-Fjotur-Caller`(1 到 40 個英文字母、數字、`-` 或 `_`)。每個名字只看得到自己的批次與計畫，它提出的計畫、給的核准，主機都記在 `local:<名字>` 底下。名字要由程式自己分清楚：拿著權杖的人可以用任何名字，所以看得到、也取消得了任何名字底下交的批次;分辨誰是誰是程式的工作。
- **答應會有的欄位:** 進度有 `id`、`model`、`instruction`、`shape`、`settings`、`state`、`counts`、`created_at`、`plan`、`weights` 與 `usage`;`results` 的每一份有 `n`、`place`、`state`、`value`、`code`、`reason`、`machines`、`usage`、`tries` 與 `used`;進度在等池子、而且前台算得出來時，有 `missing`;計畫有 `id`、`spec_hash`、`spec` 與 `state`。上面說可以是 null 的欄位，就可能是 null。
- **狀態:** 批次是 `scheduled`、`running`、`waiting_for`、`done`、`cancelled` 或 `expired`;每一份是 `waiting`、`done`、`failed`、`unreadable` 或 `too_long`。代號就是上面列的那些。
- **intent:** 同一個名字帶同一個 `intent` 再交一次，拿回的是第一次建的那批;要再跑一次，就用新的 `intent`。
- **會被拒絕的:** 沒寫名字，或名字不合規則，回 400 `bad_caller`;別的名字的批次、主人的批次，回 404 `not_found`,就像不存在一樣;刪除、寫入 `/api/models`,以及每條要網頁權杖的路徑(其他的寫入、金鑰、問答),回 403 `bad_token`。其他的讀取裡，批次的權杖開得了 `GET /api/models`、`/api/pool` 與 `/api/status`;只有 `/api/models` 在這份合約的承諾裡。權杖不對也是 403 `bad_token`:主機重新啟動、換了權杖，程式重讀一次檔案再試一次。錯誤的內容是 `{"error", "code"}`;程式看 `code`,`error` 是留作紀錄的英文句子。
- **不用換版就可能加上的:** 欄位、批次狀態、每一份的狀態、代號。程式遇到不認得的欄位就當作沒有，遇到不認得的狀態或代號就當作「還沒完成」或「失敗」,不要因此停下來。
- **權杖擋不住的:** 它讓用錯權限、或呼叫了不該呼叫的介面的程式碰不到主機的其他部分。它擋不住已經被人控制的程式：這台機器上以同一個使用者身分執行的每支程式，都能從檔案讀到網頁的權杖，也讀得到批次的資料庫，拿著網頁的權杖就能邀請機器或換金鑰。真正的隔開要讓那支程式用系統裡的另一個使用者執行：別的帳號讀不到這兩個檔案，主機送出的東西裡也都沒有權杖(2026-12-25 起)。

## 還沒有池子時：從網頁建立運算池(2026-12-13,主機那半已做;還沒在全新的機器上從頭走過)

給 product.md「安裝要比 exo、Strata 順」的第 3 步。裝好之後主機就先開著網頁，這時還沒有池子;網頁照下面兩個介面畫「建立運算池」的畫面。做的事跟 `fjotur pool create` 一樣，只是不用終端機。欄位名稱定了就不改，之後只加欄位。

### `GET /api/setup`(讀)

```json
{
  "stage": "no_pool",
  "machine": {"name": "mbp", "system": "Darwin", "memory_total_gib": 16.0, "available_gib": 7.2},
  "memory": {"keep_free_default_gib": 4.0, "keep_free_gib": null, "lend_at_most_gib": null, "lendable_now_gib": 3.2, "cards_gib": 0.0},
  "network": {"ready": true, "problems": []},
  "models": [
    {"name": "Qwen/Qwen2.5-1.5B-Instruct", "short": "Qwen2.5-1.5B", "size_gib": 1.6, "needs_gib": 2.7,
     "fits_here": true, "shortage": null, "keep_free_to_fit_gib": null, "downloaded": false, "default": true}
  ],
  "creating": null
}
```

- `stage`:`no_pool`(還沒有池子，畫建立的畫面)、`creating`(按下建立之後，看 `creating`)、`ready`(池子好了，可以問了，網頁轉到總覽)、`member`(這台已經加入別人的池子，不畫建立)、`driver`(這台已經是主控，但模型還沒排好;例如重開機後，網頁照一般的總覽畫)。
- `machine`:這台的名字(池子裡用的名字，之後可以在網頁另外取顯示名稱)、系統、總記憶體、現在可用的記憶體。
- `memory`:跟 `PUT /api/yield` 同一組設定。`keep_free_default_gib` 是這台的預設留量;`keep_free_gib`、`lend_at_most_gib` 沒設時是 null;`lendable_now_gib` 是照現在的空閒，扣掉留給主人的之後能借多少(會一直變，網頁每 2 秒重讀);建立時，處理器(或 Apple 晶片)的單位照這時的這個量借出，但最多只借選的模型的權重放上去要的量(2026-12-13 起),1.10.1 之後再加 1 GiB 給請求用:多的留給前台、交會點與主人，免得小機器一建好，前台與交會點一跑起來就不夠，馬上讓出。`cards_gib` 是顯示卡借出的量，跟留給主人的無關(顯示卡的記憶體是它自己的);主機還在盤點這台時是 null,幾秒到幾分鐘後才有。放不放得下要拿 `needs_gib` 跟「`lendable_now_gib` + `cards_gib`」比。總記憶體太小，就算全部空著，照這個預設留也放不下最小的模型時，`keep_free_default_gib` 會是放得下的最大值，以 0.5 GiB 為一級，至少 2 GiB(6 GB 的機器是 3;2026-12-25 起)。`POST /api/pool/create` 沒給 `keep_free_gib` 時，就用最後顯示的這個值，並在設定裡記下是 Fjotur 算的。
- `network.ready` 為 false 時，`problems` 是 `[{"code": "...", "message": "..."}]`,網頁照代號顯示四種語言，建立的按鈕先不能按。代號:`no_address`(這台在網路上還沒有位址，例如 Wi-Fi 還沒連上)、`port_taken`(交會點要用的埠被別的程式佔住，`message` 會說可能是哪種程式)。建立時不查 macOS 的區域網路權限：主控是別台連進來，它自己不用找區網裡的裝置(docs/connect-design.md),而且一查，macOS 會在網頁一打開時就跳出詢問。這個權限留到加入別人的池子時才用得到。
- `models`:這一版附的模型。`size_gib` 是下載的大小;`needs_gib` 是只用這台時，這台要能借出多少，模型才能一直跑下去：權重、一個請求、Fjotur 自己的程式，再加上可用記憶體平常起伏的 0.5 到 1 GiB(1.12 起;之前只算啟動要的)，因為可用的量一少於模型的那份，主機就會停掉它。網頁直接拿它跟能借的量比。它是估的。每份工作要的記憶體要等第一次啟動量過才知道，所以估得放得下、量完還是可能不夠，這時建立會停在 `not_enough_memory`;`starts_gib`(1.12 起)是啟動要的量，比 `needs_gib` 少:能借的量在兩者之間時，網頁除了少留一點，也讓主人選還是建立(`"anyway": true`);`fits_here` 是只靠這台能不能一直跑下去，拿 `needs_gib` 跟「`lendable_now_gib` + `cards_gib`」比(放不下時分兩種:這台記憶體全部空著、扣掉留給主人的就放得下的，是當下記憶體不夠，網頁說還差多少、請主人關掉一些程式，建立前會先問;其他的寫「要再加機器」,還是可以選);`downloaded` 是這台已經有這個檔;`default` 是沒選時用的那個。`keep_free_to_fit_gib`(2026-12-25 起)是放不下的模型要改成留多少給主人，現在才放得下，而且多算了主機讓停掉的模型回來前要看到的空間，所以照建議的量建好後能一直跑下去(主人想留得比這個多也可以：只要還夠啟動，帶 `"anyway": true` 就會建立，但模型之後可能會不時停下);網頁可以做成按鈕，主人按了才當成 `keep_free_gib` 送出。已經放得下，或少留也不夠(至少留 2 GiB)時是 null。
- `models[].shortage`(1.12 起):放不下的模型還缺什麼，下載任何東西之前就算好;放得下的，以及只能靠其他機器補足的，是 null。`fjotur pool create` 和 `fjotur join` 說的是同一份數字。

```json
{"available_gib": 4.0, "lacks_gib": 1.0, "keep_free_gib": 2.0, "effect": "stops", "closing_helps": true, "unfit": false}
```

  `available_gib` 是現在可用多少。`lacks_gib`(至少 0.1)是照現在留給主人的量，還要多空出多少，模型才能一直跑、停下之後也回得來;它比 `short_gib` 大，`short_gib` 只算能不能啟動。`keep_free_gib` 是照現在可用的量，主人改留多少就放得下:最少 1.5,留到 1.5 還不夠就是 null。`effect` 是改留那麼多會怎樣:`stops`(2 GiB 以上:記憶體不夠時模型會自己停下)、`slow`(低於 2:電腦可能變慢),沒有 `keep_free_gib` 時是 null。`closing_helps` 是關掉別的程式可能就夠:記憶體全部空出來時，照現在留的量模型啟動得了;在那之前 `POST /api/pool/create` 會回 409。系統自己佔多少並不知道，所以不保證。`unfit` 是兩種都不夠:只有最小的模型會這樣說，這時這台機器放不下任何模型。
- `creating`:`stage` 是 `creating` 時才有，見下。
- 這台已經在池子裡(`stage` 是 `creating`、`ready`、`driver`、`member`)時，只回 `stage`、`machine.name`、`models`(空的清單)與 `creating`,其他欄位不帶。
- 還沒有池子時，除了這兩個介面和 `GET /api/status`(回 `{"machine", "system", "stage", "processes": {}}`),其他介面都回 409 `no_pool`(`/api/usage` 回 404 `not_found`、`POST /v1/…` 回 404 `not_driver` 除外)。

### `POST /api/pool/create`(寫，要本機權杖)

```json
{"model": "Qwen/Qwen2.5-1.5B-Instruct", "keep_free_gib": null, "lend_at_most_gib": null, "anyway": false}
```

- 只有 `model` 一定要帶;兩個數量不帶就是 null(用預設),`anyway` 不帶就是 false。`anyway`(1.12 起)是 true,表示主人知道現在記憶體不夠、還是要建立：這時不會用 `does_not_fit` 拒絕，到真的建立時可用的又變少也一樣，模型會等到夠啟動再啟動。`keep_free_gib`、`lend_at_most_gib` 在建立時就寫進 `[yield]`,跟 `PUT /api/yield` 的效果一樣，網頁不用另外再送。
- 成功回 202 `{"stage": "creating"}`。接著主機會把自己換成主控重開，**網頁會有幾秒連不上本機介面**,請當成「還在建立」繼續每秒重試，不要顯示錯誤;30 秒都連不上才說出錯。
- 錯誤(格式照一般的 `{"error", "code"}`):
  - 409 `pool_exists`:這台已經有池子或已經加入了別人的(多 `stage`)。`stage` 是 `creating` 而 `creating.error` 不是 null 時不算，這時再送一次就是重試;`creating` 還在進行、沒有出錯時才回 409。
  - 404 `unknown_model`:這一版沒有這個模型(多 `available`,模型名稱的清單)。
  - 409 `retired`:這個模型已經退役，不給新的池子用(多 `instead`,改用哪個模型)。
  - 400 `bad_request`:欄位不對，例如留量是負數或比總記憶體還多(`error` 說哪個欄位)。
  - 409 `network_not_ready`:多 `problems`,同 `GET /api/setup`。
  - 409 `does_not_fit`(2026-12-25 起):這台自己放得下這個模型，只是當下可用的記憶體不夠，所以什麼都不建;多 `shortage` 和 `keep_free_to_fit_gib`(同 `GET /api/setup`)、`short_gib`(還要空出多少才能啟動，至少 0.1)和 `needs_gib`(同 `GET /api/setup`)。`can_anyway`(1.12 起)是 true,表示夠啟動、但不到 `needs_gib`:模型之後可能會不時自己停下，這時 `short_gib` 是 0,由主人選要少留一點、還是建立(同一個請求加上 `"anyway": true`),或先不建立。什麼都沒變、又沒帶 `anyway` 就再送一次，一樣會拒絕。要靠其他機器補足的模型不會回這個。
- 202 之後，主機才去開防火牆、寫設定;這一步出錯時，`stage` 還是 `creating`,`creating.step` 是 `starting`,`error` 的代號是 `firewall`(Windows 的防火牆要系統管理員按「是」才肯開，`error` 是系統說的話)或 `failed`(其他原因)。這時再送一次 `POST /api/pool/create` 就是重試。

### 建立中:`creating`

```json
{"model": "Qwen/Qwen2.5-1.5B-Instruct", "step": "downloading", "done_bytes": 734003200, "total_bytes": 1717986918,
 "error": null, "started_at": 1765612800, "step_for_s": 42}
```

- `step` 依序是:`starting`(主機換成主控重開，約 5 到 20 秒)→ `downloading`(有 `done_bytes`、`total_bytes`;已經下載過就跳過)→ `measuring`(第一次啟動時量這台的速度，約 1 到 2 分鐘，沒有百分比，網頁顯示「第一次啟動，正在測速度」)→ 然後 `stage` 變 `ready`,`creating` 變 null。
- 出錯時 `step` 停在出錯的那一步，`error` 是 `{"code": "...", "error": "..."}`,按「重試」就是再送一次 `POST /api/pool/create`(同樣的內容)。代號:`download_failed`(下載失敗，`error` 說原因，例如連不到 Hugging Face)、`disk_full`(磁碟空間不夠;要多少、剩多少寫在 `error` 裡)、`does_not_fit`(2026-12-25 起:同 `POST /api/pool/create` 的 409,只是開始建立後才知道;`error` 說還差多少)、`gave_up`(主機放棄了交會點或前台，`error` 說是哪個與原因，例如埠被佔住)、`cannot_join`(2026-12-13 起：這台的單位被交會點拒絕，一直進不了池子，`error` 是 `<單位>: <拒絕原因>`,例如名稱太長。只有「拒絕」才算;暫時連不到會一直重試，不算錯誤)、`held`(2026-12-13 起：量的時候這台的單位讓出了，`for` 是讓出原因的代號，跟 `status` 的 `yielding.for` 一樣(`pause`、`full_screen`、`on_battery`、`input`、`memory`;舊版主機沒有這個欄位),`error` 是讓出原因的英文說明，跟 `fjotur` 指令印的一樣;為了記憶體讓出時，還會說去哪裡調低「留給自己」。等原因消失就會自己接著量，不用再試一次)。`not_enough_memory`(量過之後，這台借出的量放不下這個模型)不停在 `creating`:池子已經建好，再試一次也不會變，要加機器或多借一點，所以 `stage` 直接變成 `driver`,網頁跳到總覽，由總覽說還差多少(`pool.models[...].missing`)。
- 202 之前就知道這台沒有東西可借(引擎在這台都不能跑)時回 409 `nothing_to_lend`;盤點還沒做完、要等到之後才知道時，`creating.error` 的代號是 `nothing_to_lend`。兩種都不會建立池子。
- `step_for_s`(2026-12-25 起;舊版的主機沒有):停在這個 `step` 幾秒了，整數，照主機自己的時鐘算。主機換成主控重開後會接著算，`doing` 換了也不歸零;按「重試」才重新算。
- `doing`(2026-12-25 起):這一步裡正在做什麼，主機不知道時就沒有這個欄位。`starting` 時是 `building`(查這台能跑什麼;第一次會編譯引擎)。`measuring` 時是 `layers`(量模型各層的時間)或 `together`(量能同時服務幾個請求;會留到模型排好為止，所以為此載入模型的時間也算在裡面)。
- `downloading` 之後，`step` 可能會再變回 `starting` 一陣子:檔案已經有了，但前台還沒說哪些裝置來了。這時 `step_for_s` 重新算。
- 能不能知道它還在做:`measuring` 而且沒有 `error`，表示交會點和前台都在跑;其中一個結束的話會重新啟動，或說成 `gave_up`。裝著模型的程式不在這裡看。程式還在跑卻沒有進展，分不出來。一步平常要多久不給，因為還沒有照機器種類量過。
- 這台的記憶體全空時放得下這個模型、現在卻不夠空，就不建立池子：回 409 `does_not_fit`,`short_gib` 是還要再空出多少(已經算進主人留給自己的和 Fjotur 自己的程式)。202 之後才發現時，`stage` 回到 `no_pool`,`creating.error` 的代號是 `does_not_fit`,一樣有 `short_gib`:由主人重新選。這台自己永遠放不下的模型照以前建立，其餘由別台出借。
- 沒有預估剩幾秒的欄位，因為還算不準。
- 舊版的主機沒有 `GET /api/setup`,回 404;網頁照一般的總覽畫。

### 網頁可以先用假資料的情況

`no_pool`(網路好與網路不好各一)、`creating` 的四個 `step` 各一、`downloading` 出錯、`ready`、`member`。

## 網頁從哪裡開

主機在啟動時開這個介面與網頁,印出網址(例如 `http://127.0.0.1:47315/`),不含權杖。`fjotur open`、圖示與安裝程式打開網頁時會帶著權杖;在從沒這樣打開過的瀏覽器裡只輸入網址，只會看到要怎麼打開。

## 還沒定的

- 對話紀錄要不要存:第一版不存,關掉就沒了。
