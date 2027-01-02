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

- 使用者看得到的改變,在合併它的那個 commit 裡,到 [CHANGELOG.zh-TW.md](../CHANGELOG.zh-TW.md) 與 [CHANGELOG.md](../CHANGELOG.md) 的「待發」段寫一行,中英兩版都寫。在真的機器上跑過之後,行尾加上「(真機驗過)」;沒有這個標記的,表示只有測試驗過。
- 還沒在真的機器上驗過的功能先關著,使用者碰不到,驗過才打開,這樣 main 隨時都能發。
- 版號與 tag 只由發版的人改,不會有兩個版本同時在發。
- 使用者照著做的文件，寫的是已經發布的版本:README、指南(install-guide、ai-setup、coding-tools)和官網，main 一同步他們就看得到，
  裝到的卻是最新的正式版。下一版才成立的內容，先放在自己的分支上，等那一版發布後才合併。變更紀錄的「待發」段，以及說明程式的文件
  (web-api、models、host、cores 等),則跟著程式走。
- 發版 commit 只放發版本身:`pyproject.toml` 與 `uv.lock` 的版號，以及變更紀錄。要跟著這版出去的 README 或其他文件修正，在它之前各自用一個
  commit 合併;在它之後合併的，跟下一版出去。

1. 要發的東西都已經合併進 main、推上去,變更紀錄「待發」的每一行都標了真機驗過(手上沒有那種真機時，寫明是在什麼上驗過，例如「在虛擬機上驗過」,由 Product 決定能不能就這樣發),而且 main 部署過、跑得動(brunna 上開著的 session 直接跑 main 的 HEAD)。main 公開之後，在公開 repo 對它手動跑一次 `install-check`,讓 Mac、Windows、x86_64 與 Arm 的 Linux 都裝這個 commit 打包的 wheel(`gh workflow run install-check.yml -R fjotur/fjotur --ref main -f checkout=true`),每一格都過、沒有一格被略過，才往下做。目前還要把所有需要 torch 的測試檔完整跑一次，因為合併時只跑其中五個:先在這裡對 main 跑，有問題在做發版 commit 之前就知道;發版 commit 定下來後，打 tag(第 3 步)之前對它再跑一次。在 Mac 上，用 `git archive` 取出那個 commit 的乾淨匯出，裝齊測試用到的套件再跑:`uv run --locked --group dev --group torch --group mlx --extra whole --extra front --with openai python -m pytest -q -n 8 -rs tests/`(要寫 `python -m pytest`:只寫 `pytest` 會看不到 `--with` 加進來的套件)。不能有任何一項失敗，列出的略過原因也不能有「could not import」:少了套件的測試檔會被略過而不是失敗，那樣不算跑過。只有真的顯示卡才會走的算法不在這裡面，所以顯示卡核心的測試檔另外在一台有 NVIDIA 顯示卡的機器上跑，全部都要通過;整個被略過或跑到逾時的檔不算跑過，要列出來。這種檔裡不開卡的項目，可以用別台機器上同一個 commit 的結果代替，但要在發版紀錄裡逐項列出，並寫明是哪台機器跑的、有什麼沒驗到(例如 Mac 驗不到 Windows 的編譯器)。這一項只在做發版 commit 之前，對 main 當時的 commit 跑一次，之後這一版不再合併動到程式的修改。發版 commit 定下來後，用 `git diff --stat` 跟跑過的那個 commit 比對:只差版號(`pyproject.toml`、`uv.lock`)、文件、官網(`site/`)與變更紀錄，就不用在顯示卡上重跑。除此之外只差測試檔，而那些檔不在顯示卡的測試清單裡、清單裡的測試也沒有匯入它們，程式又完全相同時，也不用重跑，但要在發版紀錄列出差了哪些檔。有其他差別(程式、測試共用的東西，例如 `conftest.py` 或 `tests/` 裡的輔助程式，或套件的版本)就要重跑。在發版 commit 上沒過就不打 tag:先合併修正，再重新做一個發版 commit。
2. 在一個分支上把 `pyproject.toml` 的版號，以及 `uv.lock` 裡 `fjotur` 的那一行版號改成新的(用手改，再跑 `uv lock --check` 確認；較新的 uv 跑 `uv lock` 會把整份檔重寫，不是只改那一行),把兩份變更紀錄「待發」段的標題改成這一版的版號與日期,整理成給使用者看的說明,在它上面再開一個空的「待發」段,其他都不動,合併進 main。
3. 在那個提交上(公開 repo 裡是 watcher 由它做出的那個 commit)打 tag `v<版號>`(附註 tag,說明寫這一版的重點，它就是 GitHub release 的說明),推 tag。發版 commit 之後才合併的修正，不打進這一版：等下一版，等不了就發下一個修版號。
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
   資料夾的 origin 時，加 `--repository <公開 repo 的 clone>`,不然 gh 會到私有的 repo 找草稿，也找不到 tag。清單的簽章 90 天後到期;到期前再跑一次同樣的指令(同一版、重簽)就延長。過期之後，安裝程式和 `fjotur upgrade` 都會拒絕最新的那一版，新的人就裝不起來。所以每次發布都要把到期日記下來，到期前兩週，下一版要已經發出去，不然就請主人把最新的那一版重簽。
   **簽章金鑰**(`release_manifest.TRUSTED`,2026-12-13 起):兩把有密碼保護的 ed25519 軟體金鑰，簽發布用的 `fjotur-release`
   在主人的 Mac 上，備用的 `fjotur-release-spare` 私鑰不放在同一台機器。之後換成硬體金鑰(FIDO2,ssh-keygen 要 Homebrew 的
   `openssh`,Mac 內建的不支援):新的公鑰加進 `TRUSTED`,由現在的金鑰簽那一版，裝過那一版的機器才認得新金鑰;舊的公鑰
   再隔一版拿掉。
7. **在乾淨的機器上裝一次**:發布後會自動跑 `install-check`(`.github/workflows/install-check.yml`),在 GitHub 的一台 Mac、一台 Windows,以及 x86_64 與 Arm 的 Ubuntu 24.04 各一台上，都沒裝過 Fjotur:照 README 的那一行安裝、用最小的模型建池子(Mac 在網頁上建,Windows 與 Linux 用 `fjotur pool create`)、從入口問一句，再 `fjotur uninstall --purge --yes`。大約 10 分鐘;失敗會寄信給主人。也可以對任何一版手動跑(Actions → install-check → Run workflow,填 tag)。它看不到的：瀏覽器有沒有真的打開、機器為主人讓出、NVIDIA 顯示卡。網頁在 Windows 上畫出來的樣子，用 `page-look` 看，手動跑(Actions → page-look → Run workflow):沒有視窗的 Edge 用假資料把每個畫面畫一遍，圖片再跟 `frontend/look/look.py` 在別的系統上拍的用眼睛比。發版不等它。
8. **README、指南與官網跟著更新**:把等這一版的文件分支合併進來，拿掉這一版已經讓它不成立的內容(修好的已知限制、暫時的做法)。官網則在安裝檢查過了之後，把 `site/template/page.html` 的 `RELEASE` 改成這一版的版號，以及簽過的 `manifest.json` 裡 `install.sh`、`install.ps1` 的 sha256,再看一遍首頁的字(支援哪些系統、模型、需要什麼)有沒有因為這一版而過時，跑 `python3 site/build.py`,再跑 `node site/devices.mjs`:它用 Chrome 以兩種手機寬度打開每一種語言，有東西比螢幕寬就會失敗(官網每次有改動要公開之前都要跑，不只發版時);過了再合併並同步到公開的 repo。官網從那裡自動部署;部署後打開看版號對不對。沒改的話，照首頁「先比對再執行」做的人會裝到舊版。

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
