[English](coding-tools.md)

# 用 coding 工具接運算池

Claude Code 這類 coding 工具，可以改用你運算池裡的模型。不管是想下一步、改檔案還是呼叫工具，都是你自己的電腦在算，不會送到 Anthropic 或其他公司，也不用有它們的帳號。這跟 [MCP 伺服器](mcp.zh-TW.md)不一樣：那種用法是工具照舊用自己的模型，只把運算池當成一個可以問的工具。

**寫程式建議用 Qwen4-35B-A3B。** 我們在 1.10.1 上用 OpenCode 讓它做了 7 件專案裡的修改，每件一次，用 64K 的上下文長度，運算池記得住一段對話。它改對 6 件，其中一件改對了，但到時限還沒有自己結束。次數還少，只能當參考；所需時間還在重量。

**大的工作請拆成小步驟交代，結果請自己執行一次再採用，** 就算它說做完了、測試都過也一樣。我們另外請它從頭寫一支約 100 行的小工具，換了幾種設定做五次，只有一次的結果能用。Qwen2.5 0.5B 和 1.5B 接得上，但太小，寫不出程式。**Qwen3.5 4B 用 8K 的上下文長度，連小修改也沒有做成：** 請它改正一支十行左右的程式裡的一個錯，Claude Code 和 OpenCode 各試四次，都沒有改對。Claude Code 每次都把上下文用完；OpenCode 有三次改完還是錯的，一次到 8 分鐘還沒做完，被我們停掉。Codex 那時每次請求都被拒絕，是 Fjotur 的錯，1.12 已經修好。上下文長度 32K 只用 Codex 試過一次，過了 8 分鐘還是什麼都沒改，被我們停掉。其他模型我們還沒有在 Fjotur 上用來改過專案。

新的運算池一開始是 8K，只夠確認接得上，不夠真的改專案；放得下的話，請在「模型」頁選 64K。選好後看旁邊的字，如果寫「每輪重讀」，每一輪都會很慢，要先[讓它記住一段對話](host.zh-TW.md#記住對話)。

用 Qwen4-35B-A3B 加 64K 要借出多少，我們在一台電腦的處理器加 RTX 4070 Ti 上量過：一共 27 GiB 跑得動，但一段對話也記不住；一共 35 GiB，設定之後記得住兩段。一台 Mac 借 11 GiB 加同一張卡，最長只到 32K。

`fjotur connect` 會幫你設定一個工具。在你寫程式的那台電腦上執行就好，可以是建立池子的那台，也可以是你自己加入池子的其他電腦。每一台都在自己的位址 `http://127.0.0.1:47312` 有池子的端點，用的是自己的金鑰，由建立池子的那台回答。

`fjotur endpoint` 會說這台有沒有端點，沒有的話是為什麼。在 Fjotur 有這個功能之前就加入的電腦，一開始是關的，要到建立池子的那台，在網頁的「API 存取」頁替它打開，或在那台的終端機執行 `fjotur pool api <機器名稱> on`。別人的電腦沒有這個端點，目前也還不會分到模型的運算。

關掉之後，只有那台電腦上的程式不能再用 API，在它的網頁上還是可以跟池子的模型對話。想讓那台完全不能用這個運算池，就在建立池子的那台執行 `fjotur pool remove <機器名稱>`，把它移除。移除後它也不再出借運算，之後要用新的邀請碼才能再加入。

```bash
fjotur connect claude-code
```

它會先問端點，模型的上下文長度是多少（模型一次能讀進去多少內容，單位是 token），再印出工具需要的設定。有兩個選項：

- `--write` 把設定寫進工具自己的設定檔。原本的檔案會先複製一份放在旁邊，只會加上 Fjotur 需要的設定，其他的不動。因為裡面有端點的金鑰，檔案會改成只有你能讀。
- `--check` 照那個工具的方式，送出一個問題和一個要呼叫工具的請求，再告訴你結果。看到 `question: 200` 和 `tool call: called …` 就是接好了。有 `failed` 的那一行會說哪裡出錯。如果是 `answered without calling the tool`，表示連線正常，只是模型這次沒有用工具。

運算池有好幾個模型時，加上 `--model <名稱>`。

上下文長度是以數字寫進工具的設定，所以之後運算池改了長度，工具不會自己跟著變，要再執行一次 `fjotur connect <工具> --write`：

- **改長之後**沒有重跑，工具會太早壓縮對話，多出來的空間用不到。
- **改短之後**沒有重跑，請求會因為太長被拒絕。
- **從 40,960 個 token 以下改到以上**：40,960 以下時，工具的系統提示（工具一開始就送給模型的說明）也會換成短的。改長再執行一次，OpenCode 和 Codex CLI 會恢復原本的；Claude Code 則要先到 `~/.claude/settings.json` 的 `env`，把 `CLAUDE_CODE_SIMPLE` 和 `DISABLE_AUTO_COMPACT` 刪掉，因為這兩項不會自動移除。

## Claude Code

```bash
fjotur connect claude-code --write --check
```

設定會寫進 `~/.claude/settings.json` 的 `env`（舊檔案留成 `settings.json.before-fjotur-<time>`）：

| 設定 | 值 |
| --- | --- |
| `ANTHROPIC_BASE_URL` | 端點的位址，不含 `/v1` |
| `ANTHROPIC_AUTH_TOKEN` | 端點的金鑰 |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL` | 運算池的模型，讓 Claude Code 的每個請求都送到它 |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | 模型的上下文長度。沒有寫的話，Claude Code 會自己猜，結果在不對的時候壓縮對話 |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | 上下文長度的八分之一，至少 4,096，最多不超過一半。關掉自動壓縮時（見下）改成八分之一、至少 1,024：上下文長度是 8,192 時就是 1,024 |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` |
| `DISABLE_AUTO_COMPACT` | `1`，只在上下文太短、自動壓縮幫不上忙時才設。不設的話，每一輪都會壓縮一次對話（在 8,192 和 16,384 時就是這樣，每一輪要多花 10 到 40 秒） |
| `CLAUDE_CODE_SIMPLE` | `1`，只在上下文長度是 40,960 個 token 以下時才設。Claude Code 完整的系統提示，在對話開始前就佔掉大約 12,000 個 Qwen 的 token，剩下的空間會太少 |

接著照平常的方式打開 Claude Code。它一開始會印出 `[claude-code:unrecognized_model]`，因為它不認得這個模型的名字，不用理它。

Claude Code 需要至少 8,192 個 token 的上下文。比這短的話，還沒用完它就會自己停下來：2,048 到 3,584 時，第一個問題就會被它拒絕；4,096 時，做到第一輪的中間就停了。端點給的長度不夠時，`--check` 會失敗，並告訴你是這個原因。關掉自動壓縮時，對話把留給回答以外的空間用完（8,192 時大約是 4,100 個 token），就會出現「Prompt is too long」。`connect` 會先說大約在哪裡會停，輸入 `/clear` 就能開始新的對話。

要改回 Anthropic 的模型，把 `--write` 留在旁邊的那份舊檔案放回去，或把那些設定刪掉就好。

## OpenCode

```bash
fjotur connect opencode --write --check
```

它會在 `~/.config/opencode/opencode.json` 加一個叫 `fjotur` 的供應商（相容 OpenAI 格式，用端點加上 `/v1` 的位址和端點的金鑰），設好模型的上下文長度、輸入和輸出上限，並把 `fjotur/<model>` 設成預設模型。舊檔案跟 Claude Code 一樣留在旁邊。

上下文長度在 40,960 個 token 以下時，它還會加一個叫 `fjotur` 的代理，設成預設。OpenCode 自己的系統提示，在對話開始前就佔掉大約 11,000 個 Qwen 的 token（OpenCode 1.19.6，含它的十個工具，以及在 `~/.claude` 底下找到的 skills 清單），比 8,192 還多，所以第一個請求就會被端點拒絕。`fjotur` 代理用自己的短系統提示，只留下讀檔、改檔和執行的工具（`bash`、`edit`、`glob`、`grep`、`read`、`write`），沒有子代理、待辦清單、抓網頁和 skills，系統提示大約是 3,400 個 token。每次回答最多用上下文的八分之一，至少 1,024；快用到剩下的空間之前，OpenCode 會先壓縮對話。用 Tab 切到 OpenCode 的其他代理時，送出的還是完整的系統提示。上下文改長之後再執行 `connect`，就會把 `fjotur` 代理拿掉。

以上在 OpenCode 1.19.6 試過。OpenCode 2（npm 套件 `@opencode/cli`）讀的是同樣的設定：我們用 2.6.7 接 Qwen4-35B-A3B、64K 的上下文長度，它能讀檔、執行指令、寫檔。40,960 個 token 以下還沒有試過；它有一些 `fjotur` 代理沒有關掉的工具，所以提示可能比上面寫的長。

在 2.6.7 看到的兩件事：

- **模型思考時，畫面只顯示 `Thinking…`**，想得久的時候會持續好幾分鐘。想看它在想什麼，按 Ctrl+P，輸入 `thinking`，在打開的設定裡用右方向鍵把 Thinking 改成 `show`、Verbosity 改成 `medium`。`opencode run --thinking` 也會印出來，但要等模型想完才印。
- **連續三個回答都寫到輸出上限時，它會放棄整件工作**（64K 時上限是 8,192 個 token），並顯示 `Response still truncated after two output token limit continuations`。Qwen4-35B-A3B 有時會把整個回答都用在思考上。我們試的幾次裡，一次只交代一小步，比較做得下去。

`opencode run` 不是在終端機裡執行時，會停下來等輸入。寫在 script 裡的話，要加上 `< /dev/null`。

## Codex CLI

```bash
fjotur connect codex --write --check
codex --profile fjotur
```

**在 1.11.3 和更早的版本，Codex 搭配 Qwen3.5 4B、Qwen3.6 35B 或 Ornith 1.5 35B 時，每次請求都會被拒絕，** 即使 `--check` 說接上了。請改用 Qwen4-35B-A3B，或換 Claude Code、OpenCode。

Codex 只支援 OpenAI 的 Responses 格式（`/v1/responses`），端點也有提供。`connect` 不會動 Codex 的 `config.toml`，而是在旁邊另外寫一個 `fjotur.config.toml`（在 `~/.codex`，或 `$CODEX_HOME`），所以只有用 `--profile fjotur` 啟動時才會用到運算池。裡面寫了一個叫 `fjotur` 的供應商（端點加上 `/v1` 的位址、Responses 格式、端點的金鑰；檔案只有你能讀）、模型、上下文長度，以及什麼時候壓縮對話：上下文只剩大約八分之一（至少 1,024 個 token）的時候。

上下文長度在 40,960 個 token 以下時，還會把 Codex 自己的系統提示換成短的（`fjotur-instructions.md`，放在同一個資料夾），並關掉子代理、目標、網路搜尋、apps、外掛、圖片工具、瀏覽器和電腦操作。不這樣做的話，Codex 0.177.4 的第一個請求大約是 10,000 個 token；關掉之後大約是 3,000，只留下 `exec_command`、`write_stdin` 兩個工具，以及問你問題的功能。

用 `codex exec` 時，`--profile` 和 `--sandbox` 要放在 `resume` 前面：`codex exec --profile fjotur --sandbox workspace-write resume --last "..."`。

## 實際用起來如何

- **三個工具都接得上，也做完了四輪的小練習**。這只能確認接得上，不代表平常寫程式的情況。練習是同一段對話，在真的運算池上做，上下文長度 8,192：建立 `hello.py`、執行、改成印出日期、再執行一次。用 Qwen4-35B-A3B（3-bit）時四輪全對，每一輪花的秒數是：

  | 工具 | 第一輪 | 第二輪 | 第三輪 | 第四輪 |
  | --- | --- | --- | --- | --- |
  | Claude Code 2.1.337（`CLAUDE_CODE_SIMPLE=1`，關掉自動壓縮） | 26.3 | 6.4 | 25.3 | 7.3 |
  | OpenCode 1.19.6（`fjotur` 代理；第一輪包含替對話取名字） | 58.6 | 11.0 | 33.8 | 9.7 |
  | Codex 0.177.4（`--profile fjotur`） | 34.4 | 5.5 | 10.9 | 5.6 |

  用 Qwen2.5 1.5B 時，Claude Code 每一輪 0.9 到 5.3 秒，但這個模型太小，寫不了程式：它呼叫不存在的工具，說自己沒有寫入的權限，最後一個檔案也沒寫出來。0.5B 更小：我們在 OpenCode 2.6.7 上請它建立並執行 `hello.py`，試了兩回，照平常的說法交代都沒建出檔案，講明要用哪個工具才建出來。那兩回 `--check` 都說接好了，所以接得上不代表寫得了程式。
- **先看運算池記不記得住對話**。coding 工具每一輪都會送出整段對話。運算池記得住的話，每一輪只要讀新的部分；記不住的話，每一輪都要整段重讀，對話越長等越久。到「模型」頁看上下文長度旁邊的字，寫「每輪重讀」就是記不住。剛裝好的運算池常常是這樣，要改得編輯第一台的設定檔：[做法在這裡](host.zh-TW.md#記住對話)。
- **好不好用，要看速度**。coding 工具會來回很多輪，每一輪都要先讀完再回答，所以一輪要多久，就看你的電腦讀和寫要多久。會先思考再回答的模型，每一輪會更久。
