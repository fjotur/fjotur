[English](ai-setup.md)

# 幫別人設定 Fjotur：給 AI 助理的步驟

這一頁是寫給 AI 助理（寫程式的代理，或有終端機可用的聊天助理）看的，它正在幫一個人用 Fjotur 把電腦合成運算池。這裡說明要執行什麼、要問對方什麼，以及怎麼確認成功了。給人看的說明是 [install-guide.zh-TW.md](install-guide.zh-TW.md)，有中文版和英文版。

安裝指令抓的是 GitHub 上最新的版本。

## 你需要對方提供什麼

- **一台電腦就能開始，也可以多台**。Apple 晶片的 Mac、Windows 電腦或 Linux 機器；Windows 和 Linux 有 NVIDIA 顯示卡會比較快，但不是必要。只有一台時，就在那台建立運算池，跳過加入的步驟；以後想跑更大的模型或更長的上下文，再讓其他機器加入。
- **每台電腦上都有終端機**，你可以在上面執行指令，或由對方執行你給的指令。
- **全部接在同一個網路上**（同一個 Wi-Fi 或網路線）。除非對方另外要求，運算池都建在家裡的網路上。在 Mac 上，macOS 會問一次要不要讓 Fjotur 尋找區域網路上的裝置；由對方自己允許。要從家裡以外連到運算池，仍然需要每台機器都裝 Tailscale，並用同一個帳號登入。這時由對方自己登入 Tailscale；絕對不要輸入、詢問或保存對方的密碼或登入碼；運算池則用 `fjotur pool create --network tailnet` 建立。
- **哪一台當第一台**，也就是建立運算池、負責接請求的那台。最好選最常開著的那台，因為它關機或睡眠時，整個運算池都不能用。它不必是對方平常工作的那台：coding 工具和對方自己的程式，在運算池裡對方自己的任何一台電腦上都能用。

## 1. 安裝，每台電腦都要

Mac 或 Linux（終端機；Linux 上如果找不到 `curl`，要先執行 `sudo apt install curl`，密碼由主人自己輸入）：

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

Windows(PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

不需要管理員權限。安裝程式會讓 Fjotur 持續執行，最後在瀏覽器打開本機網頁（透過 ssh 安裝時，改成印出網頁的位址）。裝完之後開一個新的終端機，確認 `fjotur version` 會印出版本。

## 2. 借出之前先問

`fjotur pool create` 與 `fjotur join` 會印出這台機器要借出什麼（哪個處理器或顯示卡、多少記憶體），並詢問 `lend these? [Y/n]`。

- **把這份清單給對方看，得到對方同意之後再回答**。那是對方的機器和記憶體。
- 沒有人回答時（stdin 已關閉），指令會採用預設值，也就是同意。所以在對方同意之前，不要在無人看管的情況下執行這些指令。
- 對方同意之後，你可以加上 `--yes`。
- `fjotur setup --check` 會印出這台可以借出什麼，但不會借出；先用它給對方看。

## 3. 在第一台上建立運算池

```bash
fjotur pool create
```

第一次會下載一個模型（這台借得出 8.1 GiB 以上，預設是 Qwen3.5 4B，大約 5 GB；4.0 GiB 以上是 Qwen2.5 1.5B，大約 2 GB；再少就是 Qwen2.5 0.5B，大約 0.6 GB）並顯示進度。最後會印出端點的位址和金鑰本身；不要在對話裡重複這把金鑰。

在 Windows 上，第一次 `pool create` 會請管理員核准一次，讓同一個網路上的機器能連到這台（TCP 47311，只限區域網路）。由對方自己核准；先告訴對方這是做什麼用的。

## 4. 邀請與加入，一次一台

在第一台上（名字由對方決定）：

```bash
fjotur invite macbook
```

它會印出一個邀請，是一行以 `fj1.` 開頭的文字。它只能用一次、一小時內有效，而且能讓一台機器進入運算池，所以要把它當成密碼看待：只在指定的那台機器上用，不要貼到其他任何地方（聊天紀錄、issue 或共用筆記都不行）。

在那台機器上執行下面的指令，被問到時貼上邀請（`fjotur join <invite>` 也可以，但它執行期間，那台機器上的其他程式讀得到它的命令列）：

```bash
fjotur join
```

## 5. 確認成功了

指令沒有報錯就結束，並不能證明什麼。下面每一項都要檢查：

1. 在加入的機器上，`fjotur status` 會列出這台機器的名字和它加入的運算池，並把它的單元列為執行中。`PAUSED` 或 `stepping aside` 表示它現在沒有在借出；向對方說明原因。
2. 在第一台上，`fjotur pool` 會為每台加入的機器列出帶有 `(machine <name>)` 的單元。這裡沒出現的機器就是還沒加入，不管它自己的終端機說了什麼。
3. 問運算池一個問題。`fjotur endpoint` 會印出位址、可用的模型（`<model>` 填其中一個），以及存放金鑰的檔案。從那個檔案把金鑰讀進請求裡；不要把它印在對話中。

```bash
curl http://127.0.0.1:<port>/v1/chat/completions \
  -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "<model>", "messages": [{"role": "user", "content": "Hello"}]}'
```

上面是給 Mac 或 Linux 終端機用的。在 Windows 的 PowerShell 裡：

```powershell
$body = @{ model = "<model>"; messages = @(@{ role = "user"; content = "Hello" }); temperature = 0.8; seed = 7 } | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod "http://127.0.0.1:<port>/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Headers @{ Authorization = "Bearer <key>" } -Body $body
$answer.choices[0].message.content
```

回覆裡有文字，就表示運算池能用了。告訴對方位址和金鑰檔案在哪裡；本機網頁（`fjotur open`）會顯示哪台機器在跑模型的哪一部分。

## 出問題的時候

| 它說了什麼 | 怎麼做 |
| --- | --- |
| `this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer` | NVIDIA 驅動程式太舊。請對方更新它（用 NVIDIA App 或 NVIDIA 的網站），然後再跑一次安裝程式。不要自己去裝驅動程式。 |
| `Windows Firewall does not let the other machines on this network reach port 47311` | Windows 的第一台上的管理員提示被拒絕或關掉了。告訴對方它是做什麼用的（只限同一個網路，TCP 47311），再執行一次 `fjotur pool create`，讓對方核准。 |
| `Fjotur is not allowed on the local network`（在 Mac 上） | macOS 問要不要讓 Fjotur 尋找區域網路上的裝置時，被回答了不允許。請對方到「系統設定 > 隱私權與安全性 > 區域網路」把 Fjotur 打開；打開之後，加入會自己繼續。 |
| 加入時連不到第一台機器 | 確認兩台在同一個網路上；路由器的訪客網路常會把機器隔開。 |
| `Tailscale is not logged in` | 請對方打開 Tailscale 並登入，用和其他機器同一個帳號。 |
| `Tailscale would not forward port …` | 請對方到 Tailscale 的管理頁面確認 Serve 沒有被關掉。把完整的訊息回報出來。 |
| 下載很久 | 模型只會下載一次；本機網頁（`fjotur open`）會顯示進度。 |
| 找不到 `fjotur` | 開一個新的終端機；安裝程式做的變更只對新的終端機有效。 |
| 某個單元 `ended N times in the last 10 min` | 執行 `fjotur logs <unit>`，把最後幾行回報給對方。 |

## 不先問過就不要做的事

- 改 Tailscale 的設定、它的存取規則，或對方的網路。
- 新的運算池建在家裡的網路上（同一個 Wi-Fi 或網路線）；要改用 tailnet 上的機器，用 `--network tailnet`。
- 執行 `fjotur leave`、`fjotur pool remove` 或 `fjotur uninstall`。
- 關掉讓對方的機器仍歸對方所用的讓出機制（全螢幕、筆電用電池時）。
