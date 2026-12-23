[English](home-network.md)

# 在家裡的區網裡不用 Tailscale

最後更新:2026-12-23。狀態:電腦這邊的程式做好了(Windows 當成員、Mac 當主控實測過);Mac 當成員在 Fjotur.app 裡面跑，端對端驗過(12-10),見「Mac 當成員：在 Fjotur.app 裡面跑」。

已定(2026-12-03):上線時,家裡同一個區網裡的機器要能自己找到彼此、組成池子,不必先裝 Tailscale。在外面連回家(經我們的中繼,用 iroh)不在這份;原本放在上線之後,【已定,2026-12-09】改成第一版就做。Tailscale 留著,給已經在用的人選。

## Tailscale 的池子怎麼連

2026-12-09 起預設是家裡的區網:會合點自己聽主控那台的每個位址,不是本地網段來的連線,在讀任何東西之前就關掉。Tailscale 的池子(`fjotur pool create --network tailnet`)則是這樣連:

- 會合點(`meet.py`)跑在主控那台,只聽 127.0.0.1;`reach.Tailscale` 用 `tailscale serve --tcp` 把那個埠開到 tailnet 上,所以程式自己不聽外面的網路介面。
- 其他機器的單位主動連到會合點(`--join 位址:埠`),用每台自己的憑證做 TLS-PSK(`members.py`)。位址在 `pool create` 時寫進主控的設定,`invite` 把它放進邀請碼,加入的機器存起來,之後都用這個位址。
- `reach.Reach` 本來就是介面,寫的時候就預留了「家裡的區網」當第二種做法。

## 要改的三件事

1. **會合點聽區網。** 家裡的區網沒有 `tailscale serve` 可以轉,會合點自己要聽區網。聽「所有介面」,不綁某個位址(路由器換了位址,綁住的那個就失效了);握手之前就拒絕不是本地網段來的連線(私有位址、鏈路本地位址)。之後照舊是 TLS-PSK,猜不到憑證的連線過不了握手。
2. **找到會合點現在的位址。** 邀請碼裡放主控在區網上的名字(Bonjour 的主機名稱,例如 `某台-mac-mini.local`),不放 IP(主控是 Mac 時是這樣;主控是 Windows 或 Linux 時放的是它的 IP,因為還沒有能倚靠的名字);每次連線都由作業系統把名字解析成現在的位址,路由器換了位址也找得到。macOS、Windows 10 以後、裝了 nss-mdns 的 Linux 都會解析 `.local` 的名字,iOS 也會(只要區域網路權限,不要另外核准的多播權限),所以電腦這邊不用寫任何 Bonjour 的程式。2026-12-22 起,Mac 主控的邀請碼也帶著它當時的 IP,加入的機器查不到名字時就用它。自己查位址、查不到就退回最後一次連得上的 IP(`where.Found`)已經寫好,但還沒有地方用到。廣告一個 Bonjour 服務(`_fjotur._tcp`)留到手機要做「附近的池子」清單時再做。會一直連會合點的地方(單位的連線、經會合點找另一台、程式單位)共用同一個「位址從哪裡來」的物件。現在兩種池子都是給設定裡的位址:Tailscale 的池子是固定位址,家裡的池子是名字,每次連線由系統解析。
   - **為什麼用 Bonjour 的名字,不用自己的 UDP 廣播**:手機 app 要發自己的 UDP 廣播或多播,iOS 要 Apple 另外核准的權限;解析 `.local` 的名字或用 Bonjour 找服務只要在 Info.plist 寫明。而且 macOS 上自己的多播被區域網路權限擋(見下面的實驗),系統的 Bonjour 沒有被擋。
   - **安全**:Bonjour 的回答誰都可以偽造,但偽造的只能把機器引到錯的位址,那裡過不了 TLS-PSK 握手,頂多是一次連線失敗,機器會再試。所以找位址不需要另外驗證,信任還是在握手。
3. **`reach.HomeNetwork`。** `Reach` 的第二種實作:`address()` 是這台在區網上的位址,`problems()` 在這台沒有區網位址時說出來,`open()` 請 Windows 防火牆放行會合點的埠(管理員同意一次;其他系統不用做什麼)。聽區網是會合點自己做的,也沒有廣告任何服務。`app.py` 只在一個地方決定用哪一種。

加入時兩邊各看一句確認詞,跟這件分開做。

## 實驗(2026-12-03,mini 是 macOS 27.0.1)

主機在 mini 上是使用者層的 LaunchAgent(`gui/501`)。用同一支 Python(production 的 `.venv`)當暫時的 LaunchAgent 跑,做完就移除:

| 做什麼 | 結果 |
|---|---|
| 連出去到 PC 的區網位址 | **被擋**:`No route to host`(errno 65),也沒有跳出任何詢問 |
| 自己送 mDNS 查詢(多播到 224.0.0.251) | **被擋**:同上 |
| 聽 0.0.0.0,讓 PC 連進來 | **可以**:PC 連進來成功 |
| 經系統的 Bonjour(`dns-sd -R`)註冊服務 | 註冊成功(mDNSResponder 回 registered and active);**別台看不看得到服務還沒驗**:MacBook 當時連不上,PC 上的 Python 連一般的 mDNS 查詢都收不到回答(推測是 Windows 防火牆或網路設定成「公用」),Windows 的 `Resolve-DnsName` 不查服務(PTR 回 name does not exist) |
| PC 用 Windows 自己的解析器查 mini 的 `.local` 名字 | **可以**:解析成 mini 的區網位址。mini 的系統 Bonjour 會回答網路上的人,跟我們的程式在不在 LaunchAgent 裡無關 |
| PC 上的裝置用 mini 的 `.local` 名字加埠 加入 mini 上聽區網的會合點(這個分支的程式,`only_from=on_home_network`,另外的埠與測試用的密鑰,不碰正式的池子) | **可以**:會合點收到那台裝置。PC 上用的是它現有的程式:用名字連線本來就會由系統解析,裝置這邊不用改 |

在沙箱的 shell 裡跑也一樣被擋(連出去與 mDNS)。

所以:

- **Mac 當主控可以**:別台連進來不受區域網路權限限制,別台也解析得到它的 `.local` 名字。
- **Mac 當成員(連出去到區網)**:LaunchAgent 直接跑 Python 會被擋;後來的解法見「Mac 當成員：在 Fjotur.app 裡面跑」。當時的想法是：Apple 的 TN3179 說 launchd 的 daemon 與 root 執行的程式不受區域網路權限限制;所以 Mac 上的主機要裝成帶 `UserName` 的 LaunchDaemon(安裝時要一次管理員密碼)。這一點**還沒驗**,要那台 Mac 的管理員權限才能試。
- **Windows 成員**:連出去沒有這種限制。找會合點用 Bonjour 時,要經 Windows 自己的 mDNS(系統 API),或安裝時加一條防火牆規則;還沒驗。Windows 當主控時,聽區網要防火牆允許(2026-12-09 做了:`fjotur pool create` 會請防火牆放行,管理員同意一次)。

## Mac 當成員：在 Fjotur.app 裡面跑(實驗 2026-12-09、12-10,MacBook 是 macOS 26.6.2)

macOS 擋的不是 LaunchAgent,而是還沒被允許的 app:它會問使用者，並把答案記在「負責的那個 app」上。launchd 直接啟動
Python 時，負責的是 Python 自己，詢問視窗與清單上的名字就是「python3.13」。

| 試了什麼 | 結果 |
|---|---|
| LaunchAgent 直接跑 venv 的 Python,還沒允許 | 被擋,`EHOSTUNREACH`(errno 65) |
| 同一個，按了允許「python3.13」之後 | 連得上 |
| LaunchAgent 跑一個 ad-hoc 簽章的 app 裡的程式(它只負責帶起 Python),plist 加 `AssociatedBundleIdentifiers`;這時 python3.13 已經允許了 | **被擋**:在 app 底下，算的是 app 的權限 |
| 按了允許之後(清單上寫「Fjotur」) | 連得上;孫行程也連得上，用 IP 或 `.local` 名字都可以 |
| 同一個 bundle id 的 app:換了位置、改了 Info.plist 並加圖示、換了程式重簽 | 都連得上，沒有再問：權限跟著 bundle id 走 |

所以主機和選單列的圖示都在 `~/Applications/Fjotur.app` 裡面跑(`host/macos_app.py`)。app 裡的程式是
`host/macos/launcher.c` 編好的檔，兩種 Mac 包在同一個檔裡;大部分的 Mac 沒有編譯器，所以把編好的檔放進套件。它只負責
帶起它被給的指令，並把 launchd 的停止訊號傳下去。安裝時,只有版本、程式或圖示變了才重寫這個 app,用 `codesign -s -` 自己簽(不需要 Apple
帳號);bundle id 固定是 `com.fjotur.Fjotur`,所以升級不會再問。使用者第一次加入時，會被問一次「Fjotur」要不要找區域
網路上的裝置。

python3.13 自己的權限關掉之後(12-10 18:36),在正式的 Fjotur.app 裡面用 IP 連 mini 連得上，但用 `.local` 名字查不到。
從 ssh 試也一樣:`/usr/bin/python3`(清單上允許了)查得到,python3.13 查不到;app 自己的程式(同一個 bundle id)查得到。
可見 macOS 判斷「查區網上的名字」時，看的是發問的那個程式本身，不是它在哪個 app 裡面跑;判斷「連線」時，看的才是 app。
所以 app 的程式多了 `Fjotur --resolve NAME`,並把自己的路徑放進 `FJOTUR_APP` 交給它啟動的程式;有這個環境變數的
Python 行程，查 `.local` 名字時改請 app 代查(`names.py`),其他名字照舊。

12-10 19:01 端對端驗過(python3.13 自己的權限關著):mini 開一個暫時的區網池子(自己的埠，不動正式的 tailnet 池子),
MacBook 的 `fjotur join`、主機、單位都在 Fjotur.app 裡面跑，用邀請碼裡的 `Alexs-Mac-mini.local` 加入;主控看得到 MacBook
的硬體回報，一題對話由 MacBook 的單位回答。在終端機跑 `fjotur join` 時，算的是終端機自己的權限，新使用者會被問一次「終端機」要不要找區域網路上的裝置，
而且看不出為什麼要。所以 `join` 自己不碰區網：它把邀請碼存在設定旁，啟動主機，由在 Fjotur.app 裡跑的主機拿去換憑證，
`join` 在終端機上等主機說結果(12-10 19:14 在 MacBook 上驗過：從 shell 跑 `join`,主機換成憑證，四秒後 `join` 說加入了，
接著池子的一題對話由 MacBook 回答)。這樣只會問一次「Fjotur」。等主機換憑證時,`join` 用系統的語言說它在等什麼：主機連路由器都是「no route to host」時，就是 macOS 還不讓 Fjotur 上區網，前 30 秒說「macOS 正在問…請按「允許」」,超過 30 秒說「Fjotur 沒有區域網路的權限：到系統設定…打開」(按過「不允許」的人不會再被問);連得到路由器、只是主控不回，就說主控可能沒開或不在這個網路上(12-10 在 MacBook 上量過：在 Fjotur.app 裡連路由器是逾時，不是被擋;python3.13 自己的權限關著時是立刻 errno 65)。還在終端機碰區網的只剩 `fjotur leave`(告訴池子這台要走;
連不到時它會說「主控可以用 `fjotur pool remove` 把這台移出」)與 `join --no-install`。還沒驗的：一台全新的 Mac 上第一次
的詢問長什麼樣子。

## 以後手機要「附近的池子」時:各平台廣告與尋找服務的做法(一個介面,各一個實作)

| 平台 | 廣告(主控) | 尋找(成員) |
|---|---|---|
| macOS | 系統的 mDNSResponder(`dns-sd -R`,或 dns_sd API) | 同上(`dns-sd -B`/`-L`),是否受區域網路權限限制要驗 |
| Windows | 系統的 `DnsServiceRegister`(Windows 10 1809 起) | 系統的 `DnsServiceBrowse`;或 Python 的 mDNS 加防火牆規則 |
| Linux | Avahi(`avahi-publish`)或純 Python 的 mDNS | Avahi 或純 Python |
| 手機 | 不當主控 | iOS 的 `NWBrowser`(Info.plist 寫 `NSBonjourServices` 與 `NSLocalNetworkUsageDescription`) |

## 順序

1. 「位址從哪裡來」的物件,接到所有用到會合點位址的地方;Tailscale 的池子行為不變(測試證明)。
2. 會合點聽所有介面、握手前拒絕非本地來源。
3. 邀請碼放主控的 `.local` 名字;PC 對 mini 實測(Windows 當成員、Mac 當主控,這個方向不需要管理員密碼)。
4. `reach.HomeNetwork` 與 `app.py` 的選擇;`pool create` 預設用哪一種。**做了**:2026-12-09 起預設是家裡的區網。
5. Mac 當成員。**2026-12-10 做了**:主機改在 Fjotur.app 裡面跑,沒有用 LaunchDaemon,所以不需要管理員權限。

## 還沒定、還沒驗的

- Windows 當主控時,別台解析不解析得到它的 `.local` 名字(Windows 10 以後會回答自己的名字,但要驗);解析不到就要用 Bonjour 服務。在那之前,這種主控的邀請碼放的是 IP,路由器換了位址就連不到。
- 經系統 Bonjour 廣告的服務別台看不看得到、PC 為什麼收不到 mDNS 的回答:只有做手機的「附近的池子」時才要。
- 有些路由器的 Wi-Fi 會擋用戶端之間的多播(用戶端隔離);那時只能用存起來的位址,要讓使用者看得到原因。
