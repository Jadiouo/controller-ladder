# Splitting the Credit Between Estimation and Scoring: A Case Study on a Simulated Whip

（中文：功勞怎麼分給估計與評分？以模擬甩鞭為例的案例研究）

**機械臂要把一條鏈子甩向搆不到的目標，而且不知道鏈子的物理參數。把每個候選揮法放到幾個稍微不同的模型上評分（4 次 rollout），比只在一個模型上評分（1 次），每 100 次揮動多成功約 11 次。我最初的結論是這比把參數估得更準更值得，但讓估計器那一邊也有 4 次 rollout 之後，這個結論就不成立了（事後分析）。**

[English](README.md) | [技術報告（PDF，英文）](paper/report.pdf) | arXiv：尚未上線 | **[互動網站](https://jadiouo.github.io/controller-ladder/)** | **[在瀏覽器裡玩擂台](https://jadiouo.github.io/controller-ladder/arena/)**

規劃器要對一個物理參數未知的系統出手時，有兩條路可以變好：把參數估得更準，或是在候選計畫之間選得更小心。這個 repo 放的是一項研究背後的程式、保存下來的結果，以及七個模擬任務的瀏覽器版本。研究在同一個任務上比較這兩條路：一隻模擬機械臂把鏈子甩向遠處的目標。它是一個任務、一個模擬器的案例報告，沒有提出新方法，也不主張兩條路在一般情況下哪一條比較好。

大部分的程式、實驗、統計與文字草稿是 AI 代理在作者指示下完成的，見[AI 工具使用揭露](#ai-工具使用揭露)。

![七個任務](paper/figures/fig_tasks.png)

*七個任務：(a) 甩鞭（主要測試場景）、(b) 追蹤、(c) 平衡桿、(d) 接球、(e) 投籃、(f) Push-T、(g) 雜耍。每個畫面都是標稱參數下的 MuJoCo 渲染，取自古典老師在校準種子上的一次執行。*

## 研究發現了什麼

鏈子有 13 個未知的物理參數。手臂先短暫晃動，從感覺到的訊號估出參數，想像幾個候選揮法，再挑一個。不知道參數，讓這個規劃器的成功率約少 22 個百分點：用真實參數是 84.8%，用擬合參數是 62.5%（一次規劃、一個模型；事後分析）。可以改進的地方有兩個：

- **換估計器：** 把古典擬合換成學習式估計器（用模擬資料訓練的神經網路）。
- **換揮法的評分方式：** 保留估計值，但每個候選揮法都在中心估計和另外三個稍微不同的模型上各模擬一次，再依四次的結果挑選。這叫*多模型評分*：每個候選 4 次 rollout；單模型評分只有 1 次。

以下的百分點都是成功率的差距，方括號沒有特別註明時是 95% 信賴區間。「事先指定」指比較方式和判定規則在執行前就寫好，「事後」指分析是看過資料之後才決定的。

**比較越做越公平，答案也跟著改變。**

1. **第一個答案。** 800 回合的確認實驗中，古典擬合加多模型評分，比學習式估計器加單模型評分多 +5.8 百分點 [1.8, 9.9]（事先指定）。
2. **規劃次數沒有拉平。** 多模型那一邊還多規劃了三次、多三個候選。事後在同一批回合上把這兩項拉平，兩種改法就分不出來：各 8 個候選時 −1.2 [−5.2, 2.9]，各 11 個候選時 −0.4 [−4.2, 3.5]（事後）。
3. **重新做實驗。** 2,000 個新回合，兩邊都規劃四次、各 11 個候選，評分用和模擬受控系統相同的時間步長。換評分方式比換估計器多 +5.0 百分點 [1.7, 8.3]（99% 區間，事先指定），**條件是每個候選 4 次對 1 次 rollout**。
4. **rollout 次數也沒有拉平。** 讓學習式估計器也有 4 次 rollout（同一個模型加上雜訊），它到 80.7%，古典擬合加多模型評分是 78.3%：古典減學習為 −2.4 百分點 [−4.9, 0.0]（事後）。rollout 次數拉平之後，「換評分規則比換估計器值得」這個最初的結論就不成立。另外，第 3 步的差值如果只用第一次規劃的 8 個候選來算，是 +1.5 [−1.2, 4.2]（事後）。

同一批 2,000 回合的成功率（兩邊都是四次規劃、11 個候選）：

| 評分規則（每個候選的 rollout 次數） | 古典擬合 | 學習式估計器 |
|---|---|---|
| 單模型（1） | 65.9% | 73.3% |
| 多模型（4） | 78.3% | 82.6% |
| 一個模型加雜訊（4） | 72.4% | 80.7% |

**站得住的發現。**

- **每個候選多評幾次很值得。** 在同一批候選上，多模型評分（4 次）比單模型評分（1 次）多 +10.8 百分點 [9.3, 12.4]（事先指定）。一個模型加雜訊（同樣 4 次）對兩種估計器也都有幫助。
- **好的估計器仍然有用。** 單模型評分下，學習式估計器比古典擬合多 +7.4 百分點 [4.7, 10.2]（73.3% 對 65.9%，事後）。
- **增益可以從兩條路來。** 評分模型只在揮動的起始狀態上不同，或只在模擬揮動用的參數上不同，各自都拿回至少一半的多模型增益（事先指定）。兩個「一半」不能相加，這也沒有解釋為什麼。
- **真實參數已知時，多評幾次仍有幫助：** 84.8% 提高到多模型的 90.6%，或一個模型加雜訊的 90.8%（8 個候選、一次規劃；描述性結果）。

**限制。** 只有一個模擬任務、一組訓練好的網路，沒有實體機器人。甩鞭是作者自己加上感測器雜訊、摩擦和質量變異調難的，調到有改進空間為止。信賴區間涵蓋回合之間的變異（包括每個回合自己的搜尋種子），不涵蓋網路的訓練和設定的選擇。兩邊的計算量和訓練資料沒有拉平。沒有確立任何機制，也沒有量測挑出來的揮法是否比較耐擾動。這些結果不代表「評分勝過估計」，也不代表學習式方法勝過古典方法。

**數字從哪裡來。** 程式：`experiments/spike19/`（800 回合）和 `experiments/spike20/`（2,000 回合）。結果：`results/spike19/`、`results/spike20/`，逐回合資料在 `episodes.csv.gz`（一回合一列）。事後分析：`paper/support/stats/`。不用跑模擬就能重算並核對：

```bash
python experiments/spike19/table_from_episodes.py
python experiments/spike20/table_from_episodes.py
```

**關於論文。** 這批結果的技術報告是 [`paper/report.pdf`](paper/report.pdf)，補充材料是 [`paper/supplement.pdf`](paper/supplement.pdf)。它取代了一份舊版（不放在這個 repo）。舊版的結論是「選擇規則比估計器有用」，但它依據的比較裡，多模型那一邊同時有較多的規劃次數、候選和 rollout。

七個任務都能在瀏覽器裡玩：七個都跑在 MuJoCo WASM 擂台上，而且每一個都對照 Python 實作驗證過（見 [`web/arena/VALIDATION.md`](web/arena/VALIDATION.md)）。這項研究背後是一套 MuJoCo 框架：機器人、任務、擾動（「弱點」）、控制器（PID、computed-torque + LQR、iLQR、iLQR-MPC、MPPI、residual RL，以及 BC、MIP、diffusion、flow matching 等模仿學生）和評估程式都接在同一個介面上，所以每一次比較都用同樣方式記錄和製表。

## 影片

每支影片都是模擬器的渲染，以小 GIF 內嵌（點一下看 MP4）。影片是在校準種子（不是測試種子）上渲染的。有第二支影片的任務，它是在某個校準種子上，古典老師一旦被注入單一模型誤差就會失敗的例子。每個任務的目標、老師與它在研究中的角色，見[專案網站](https://jadiouo.github.io/controller-ladder/#tasks)。

**甩鞭：主要測試場景。** 手臂甩動一條由十節膠囊組成的鏈，讓鏈尖通過離目標 0.08 m 以內，而目標在手臂 1.0 m 的觸及範圍之外。鏈的狀態觀測不到。

| 標稱 | 有模型誤差：鏈短 10% |
|---|---|
| [![whip 標稱](docs/media/whip_success.gif)](web/media/whip_success.mp4) | [![whip 失敗](docs/media/whip_failure.gif)](web/media/whip_failure.mp4) |

**其他任務。**

| 任務與條件 | 影片 |
|---|---|
| 追蹤：古典老師，標稱系統 | [![tracking](docs/media/tracking.gif)](web/media/tracking.mp4) |
| 平衡桿：古典控制器（只跑古典階梯） | [![pole balance](docs/media/pole_balance.gif)](web/media/pole_balance.mp4) |
| 球拍雜耍：古典老師 | [![juggling](docs/media/juggling.gif)](web/media/juggling.mp4) |
| 接球：標稱 | [![catch 標稱](docs/media/catch_success.gif)](web/media/catch_success.mp4) |
| 接球：有模型誤差，球的觀測延遲 10 ms | [![catch 失敗](docs/media/catch_failure.gif)](web/media/catch_failure.mp4) |
| 投進籃子：標稱 | [![toss 標稱](docs/media/toss_success.gif)](web/media/toss_success.mp4) |
| 投籃：有模型誤差，釋放時間晚 40 ms | [![toss 失敗](docs/media/toss_failure.gif)](web/media/toss_failure.mp4) |
| Push-T：標稱 | [![push-t 標稱](docs/media/push_t_success.gif)](web/media/push_t_success.mp4) |
| Push-T：有模型誤差，感測器延遲 30 ms | [![push-t 失敗](docs/media/push_t_failure.gif)](web/media/push_t_failure.mp4) |

## 快速開始

Python >= 3.10（`pyproject.toml`）。相依套件：numpy、scipy、mujoco、pillow（ffmpeg 執行檔可選，用來輸出 mp4）。`pyproject.toml` 沒有鎖定 MuJoCo 版本。用來驗證瀏覽器擂台的 Python 參考是 `mujoco` 3.17.0 wheel（瀏覽器擂台用 npm 套件 mujoco@3.1.16，其 WASM 回報版本為 MuJoCo 3.5.1）。

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest
python -m pytest -q                              # 全部測試，序列執行
python -m pytest -q tests/test_spike_repro.py    # spike01/02 的數值重現（experiments/spike/ 與 experiments/spike02/ 必須沒被改過）
python scripts/demo_ladder.py                    # 約一分鐘；把表格與 mp4 寫到 results/arena_demo/
python -m http.server -d web                     # 在本機架起作品集網站與瀏覽器擂台
```

單元測試不會寫入 `results/.test_access.log`。在鎖定種子集上的真實評估才會寫入（這個 log 不在這份匯出裡）。影片後端：`MUJOCO_GL=egl`（由 `arena.viz` 自動設定）。部分實驗（`spike*/`、`arena/learn`、`arena_mjx`、`scripts/mjx_*`）另外需要 torch 和／或 JAX/MJX（較大的執行還需要 GPU）；跑測試不需要它們。

### 重現表格

- 每個實驗是一個 `experiments/spikeNN/` 資料夾（程式），輸出在 `results/spikeNN/`（`table.md`、JSON 摘要，以及體積小的逐回合資料）。`experiments/README.md` 是索引：每個實驗一列，寫它測什麼、結果檔是哪個、用在哪裡。機制後續實驗是 `spike17a`，重測理想化甩鞭 headroom 的是 `spike18a`。
- 舊版論文用描述性的名稱稱呼各方法（baseline、fitted-robust、learned-single、learned-robust、用真實參數的規劃器）。repo 裡的檔案用簡短代號（R0、C-ens、L-ens、B、R1）和種子集名稱（TEST-C、TEST-D、MECH），對照表見 `paper/report.pdf` 附錄 A 的表 3。
- `docs/experiments.tsv` 逐次列出假設編號、種子、指令與結果檔。`docs/canonical_numbers.md` 把舊版論文用到的每個數字對應到一次執行、結果檔的行號與指令。這兩個檔不含 `spike19` 和 `spike20`；`spike19` 和 `spike20` 見 `experiments/README.md` 的說明。
- 便宜的路徑（不用模擬）：`spike19` 和 `spike20` 用上面的 `table_from_episodes.py`。下列其他腳本用本 repo 附的資料重建表格，輸出和附上的 `table.md` 逐字相同（已在全新 clone 上確認）：`python experiments/spike15a/stats15.py`（TEST-C 階梯）、`python experiments/spike15b/report15.py`、`python experiments/spike13b/report13.py`、`python experiments/spike11a/report11.py`、`python experiments/spike12a/report12.py`、`python experiments/spike16a/report16.py`。`spike18a` 的逐回合檔案在 `results/spike18a/ep.tar.gz`，表格在 `results/spike18a/table.md`。其他表格腳本（例如 `spike15e/stats15e.py testd`、`spike17a/analyze17a.py`、`spike10b/report10b.py`、`spike13a/report13.py`、`paper/support/stats/equivalence.py`）需要的逐回合資料太大，沒有放進公開版；執行時會因找不到檔案而停止，不會改動附上的表格。
- 完整重跑用 `docs/experiments.tsv` 裡的指令。有些很久（好幾個小時；RL 訓練），少數用到鎖定測試種子，這些只能評估**一次**：不要重跑 TEST-B、TEST-C、TEST-D。
- TEST-D 用到的凍結甩鞭估計器權重已附上（`results/spike15c/models/`，15 MB）。其他權重、訓練資料分片與大型陣列因為體積沒有附上。由它們導出的表格有附上。

### 一段話說明評估協定

種子分成互不重疊的集合：CAL（調參）、HOLD / NEW（模型選擇與新鮮種子檢查）和 TEST 集：0-49（較早的實驗，重複使用過），以及鎖定集 TEST-B 20000-20499、TEST-C 30000-30499、TEST-D 40000-40499，各自在所有選擇都凍結之後只評估一次。機制後續實驗用的是一組 500 個的新種子（MECH，707000-707499），它是新的，但不是鎖定集。後來的實驗又用了新的種子區段：710000-710799（`spike19`）和 711000-712999（`spike20`）。學習者的失敗要先通過健全性檢查才會被當成結果來讀（它必須先學會一個刻意注入、已知學得會的修正）。假設、指標與判定規則是在各次實驗之前寫好的（見下面「關於事前訂好的規則」）。信賴區間是對回合做配對百分位 bootstrap 的區間，包含每個回合自己的搜尋種子帶來的變異，不包含網路的訓練和設定的選擇。這套協定是產出這些結果的工具，不是論文的貢獻。

## Repo 結構

| 路徑 | 內容 |
|---|---|
| `arena/` | 機器人、任務、擾動、控制器、評估、視覺化、學習（BC/MIP/diffusion/flow） |
| `arena_mjx/` | JAX/MJX 向量化環境與 PPO（GPU） |
| `experiments/` | 實驗程式，一個研究一個 `spikeNN/` 資料夾；`experiments/README.md` 是索引 |
| `scripts/` | 展示與 MJX 效能測試 |
| `tests/` | 單元測試與數值重現測試 |
| `web/` | 作品集網站、任務影片（`web/media/`）與瀏覽器內的 MuJoCo 擂台（`web/arena/`，對 Python 的驗證見 `web/arena/VALIDATION.md`） |
| `docs/` | `experiments.tsv`（每次執行一列）、`canonical_numbers.md`（論文用到的數字）、`ARCHITECTURE.md`，以及 `media/`（這份 README 用的 GIF，由 `web/media/*.mp4` 轉出） |
| `paper/` | `report.pdf`：技術報告；`supplement.pdf`：報告的補充材料（學習式控制器）；`figures/`：任務渲染圖與其腳本；`support/stats/`：等價性、分解與事後分析的腳本和輸出 |
| `results/` | 結果檔：表格、JSON 摘要、體積小的陣列，以及凍結的甩鞭估計器權重 |
| 頂層 | `README.md`、`README.zh-TW.md`、`CITATION.cff`、`LICENSE`、`THIRD_PARTY_LICENSES.md`、`pyproject.toml`、`requirements-lock.txt` |

架構、怎麼新增任務／控制器／擾動，以及設計決定：`docs/ARCHITECTURE.md`。

## 關於事前訂好的規則

規則在各次實驗之前就寫好，每個鎖定測試集也只在所有選擇定案之後評估一次。沒有外部登記平台，也沒有第三方時間戳，所以事情發生的先後順序靠的是作者自己的紀錄。這個 repo 是整理過的匯出版本，只放程式與結果檔。`spike19` 和 `spike20` 的規則卡與輸入檔 SHA-256 放在 `results/spikeNN/lock.json`。規則卡、各實驗的筆記與完整的流程紀錄由作者保存，可來信索取（聯絡方式見論文作者欄）。

## AI 工具使用揭露

研究問題、任務的選擇、每一次方向改變，以及假設卡裡記錄的每一個決定，都由作者做出。大部分的程式碼、實驗的執行、統計分析與論文初稿的撰寫，是由 AI 代理（Anthropic 的 Claude 模型，透過 Claude Code 使用）在作者指揮下完成。草稿的內部審查也是用 AI 代理模擬的。作者檢查了結果，並對內容負全責。

## 引用

```bibtex
@misc{ho2026controllerladder,
  title  = {Splitting the Credit Between Estimation and Scoring:
            A Case Study on a Simulated Whip},
  author = {Ho, Hao-Ting},
  year   = {2026},
  note   = {Technical report},
  url    = {https://github.com/Jadiouo/controller-ladder}
}
```

引用中繼資料：[`CITATION.cff`](CITATION.cff)。

## 授權

MIT，見 [`LICENSE`](LICENSE)。隨附的第三方檔案沿用各自的授權，見 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。
