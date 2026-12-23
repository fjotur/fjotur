[English](coding-tools.md)

# 從寫程式的工具使用池子

像 Claude Code 這樣寫程式的代理，可以把你池子提供的模型當成它自己的模型：它規劃的每一步、每一次編輯和每一次工具呼叫，都在你的機器上計算。不會有任何東西送到 Anthropic 或其他供應商，你也不需要在它們那裡開帳號。這和 [MCP 伺服器](mcp.zh-TW.md)不同，在那種用法裡，代理保留它自己的模型，只把池子當成它的工具之一來問。

`fjotur connect` 會幫你設定一個工具。在驅動者上執行它，也就是建立池子、提供端點的那台機器（`fjotur endpoint` 會告訴你是哪一台）。**寫程式的工具本身也要在那台上開**：家裡網路的池子，端點只在那台上回應，設定也寫在那台：

```bash
fjotur connect claude-code
```

它會問端點，模型提供的文字長度是多少，然後印出工具需要的設定。有兩個旗標：

- `--write` 會把設定寫進工具自己的設定檔。原本的檔案會先複製一份放在旁邊，只合併進 Fjotur 自己的鍵，而且檔案會改成只有你讀得到，因為它之後會存著端點的金鑰。
- `--check` 會用那個工具的送法，送出一個問題和一個會呼叫工具的請求，並說明拿回了什麼。看到 `question: 200` 和 `tool call: called …` 就是兩樣都成功;有 `failed` 的那一行會說哪裡出錯;`answered without calling the tool` 表示接得通，只是模型那次沒有用工具。

池子提供不只一個模型時，加上 `--model <name>`。

它問到的長度會以數字寫進工具的設定，所以池子之後換長度時，工具不會跟著變。換過長度後要再跑一次 `fjotur connect <工具> --write`:長度變長時，不重跑的話工具會太早壓縮對話，多出來的空間用不到;長度變短時，工具送出的請求會因為太長被拒。長度在 40,960 個 token 以下時，設定還會把工具自己的提示換成短的(見下面各工具),換到更長的長度再跑一次，OpenCode 和 Codex CLI 就會用回自己的提示；Claude Code 要先從 `~/.claude/settings.json` 的 `env` 拿掉 `CLAUDE_CODE_SIMPLE` 和 `DISABLE_AUTO_COMPACT`，因為這兩項不會自動移除。

## Claude Code

```bash
fjotur connect claude-code --write --check
```

這會寫進 `~/.claude/settings.json` 的 `env` 部分（舊檔案保留為 `settings.json.before-fjotur-<time>`）：

| 設定 | 值 |
| --- | --- |
| `ANTHROPIC_BASE_URL` | 端點的位址，不含 `/v1` |
| `ANTHROPIC_AUTH_TOKEN` | 端點的金鑰 |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL` | 池子的模型，讓 Claude Code 發出的每個請求都送到它 |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | 模型提供的長度。沒有它的話，Claude Code 會用猜的，然後在錯誤的時機壓縮對話 |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | 那個長度的八分之一，至少 4,096，而且絕不超過它的一半。它的壓縮關掉時（見下），則是八分之一、至少 1,024：在 8,192 時是 1,024 |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` |
| `DISABLE_AUTO_COMPACT` | `1`，只在視窗小到 Claude Code 自己的壓縮幫不上忙時才設：不設的話，它會每一輪都壓縮對話（在 8,192 和 16,384 時就是這樣，每一輪要花 10 到 40 秒） |
| `CLAUDE_CODE_SIMPLE` | `1`，只在模型提供的長度是 40,960 個 token 以下時才設：Claude Code 完整的提示在對話開始前就大約佔了 12,000 個 Qwen 的 token，會留下太少空間 |

接著照常啟動 Claude Code。它啟動時會印出 `[claude-code:unrecognized_model]`，因為它不認得池子裡模型的名字；這是正常的。

Claude Code 需要模型提供至少 8,192 個 token。告訴它的長度比這少時，它會在視窗還沒滿之前就自己停下來：在 2,048 到 3,584 時，它會拒絕第一個提示；在 4,096 時，它會在第一輪中途停下。端點提供的長度不夠時，`--check` 會帶著這個原因失敗。壓縮關掉時，對話到達視窗減掉留給回答的空間（在 8,192 時大約是 4,100 個位置）時，會以「Prompt is too long」結束；`connect` 會說在哪裡結束，而 `/clear` 會開始一段新的對話。

要回到 Anthropic 的模型，就把 `--write` 留在檔案旁邊的那份複本放回去，或把那些鍵移除。

## OpenCode

```bash
fjotur connect opencode --write --check
```

這會在 `~/.config/opencode/opencode.json` 裡加入一個名叫 `fjotur` 的供應商（相容 OpenAI，端點的位址加上 `/v1`，端點的金鑰），設定模型的 context、輸入與輸出上限，並把 `fjotur/<model>` 設成預設模型。舊檔案和 Claude Code 一樣，保留在旁邊。

模型提供的長度是 40,960 個 token 以下時，它還會加入一個名叫 `fjotur` 的代理，並把它設成預設。OpenCode 自己的提示在對話開始前就大約佔了 11,000 個 Qwen 的 token（OpenCode 1.19.6，帶著它的十個工具，並列出它在 `~/.claude` 底下找到的 skills），比 8,192 的視窗裝得下的還多，所以端點會拒絕它的第一個請求。`fjotur` 代理有它自己的短提示，而且只有讀、改和執行檔案的工具（`bash`、`edit`、`glob`、`grep`、`read`、`write`）；少了子代理、待辦清單、抓網頁和 skills，它的提示大約是 3,400 個 token。回答限制在視窗的八分之一、至少 1,024，而 OpenCode 會在提示碰到剩下的空間之前壓縮對話。OpenCode 的其他代理（Tab）仍然會送出它完整的提示。視窗比較大時，`connect` 會再把 `fjotur` 代理拿掉。

以上在 OpenCode 1.19.6 試過。OpenCode 2（npm 套件 `@opencode/cli`）讀的是同樣的設定，這是看 2.6.7 的原始碼得知的，還沒有實際試過。它多了一些 `fjotur` 代理沒有關掉的工具，所以長度在 40,960 個 token 以下時，提示可能比上面寫的長。

`opencode run` 在 stdin 不是終端機時，會等 stdin 的輸入：從 script 執行時，給它 `< /dev/null`。

## Codex CLI

```bash
fjotur connect codex --write --check
codex --profile fjotur
```

Codex 只講 OpenAI 的 Responses 格式（`/v1/responses`），而端點有提供這個格式。`connect` 會寫一個它自己的 profile，也就是放在 Codex 的 `config.toml` 旁邊的 `fjotur.config.toml`（在 `~/.codex`，或 `$CODEX_HOME`），並保持 `config.toml` 原樣：Codex 只有在用 `--profile fjotur` 啟動時才會用池子。這個 profile 指定一個名叫 `fjotur` 的供應商（端點的位址加上 `/v1`、Responses 格式、端點的金鑰；檔案只有你讀得到）、模型、模型提供的長度，以及 Codex 在哪裡壓縮對話：在提示到達視窗減掉八分之一之前，而且至少 1,024。

模型提供的長度是 40,960 個 token 以下時，這個 profile 還會把 Codex 自己的提示換成一個短的（`fjotur-instructions.md`，放在 profile 旁邊），並關掉它的子代理、目標、網路搜尋、apps、外掛、圖片工具、瀏覽器和電腦操作。不這樣做的話，Codex 0.177.4 的第一個請求大約是 10,000 個 token；關掉之後大約是 3,000，只剩它的工具 `exec_command` 與 `write_stdin`，以及它向使用者提問的功能。

`codex exec` 的 `--profile` 與 `--sandbox` 要放在 `resume` 之前，不是之後：`codex exec --profile fjotur --sandbox workspace-write resume --last "..."`。

## 實際用起來如何

- **目前檢查過的**：在模型提供 8,192 個 token 的情況下，三個工具都在一個真實的池子上跑完同一段對話的四輪：建立 `hello.py`、執行它、改成印出日期、再執行一次。在 Qwen4-35B-A3B（3-bit）上，Claude Code 2.1.337（`CLAUDE_CODE_SIMPLE=1`，壓縮關掉）四輪全對，分別花了 26.3、6.4、25.3 和 7.3 秒；OpenCode 1.19.6（`fjotur` 代理）花了 58.6、11.0、33.8 和 9.7 秒，它的第一輪包含了替對話命名的那個請求；Codex 0.177.4（`--profile fjotur`）則花了 34.4、5.5、10.9 和 5.6 秒。在 Qwen2.5 1.5B 上，Claude Code 每一輪花 0.9 到 5.3 秒，但這個模型太小，寫不了程式：它呼叫了一個不存在的工具，說它沒有寫入的權限，最後一個檔案也沒寫出來。這四輪很短，只能確認工具接得上，不代表平常寫程式的情況。
- **先看你的池子記不記得住對話**。寫程式的工具每一輪都會送出整段對話。池子記得住時，每一輪只讀新的部分；記不住的話，每一輪都要整段重讀，對話越長就等越久。剛裝好的池子常常一段都記不住：[怎麼看，以及怎麼讓它記住一段](host.zh-TW.md#記住對話)。
- **速度決定它有多好用**。代理會送出很多輪，每一輪都是先讀再寫，所以一輪要花的時間，就是你的機器讀完加上寫完所花的時間；會先思考再回答的模型，每一輪要花得更久。
