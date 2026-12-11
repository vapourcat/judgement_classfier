# BERT 為基礎之兒少傷害判決書分類器
### A BERT-based Classifier for Child-Harm Court Judgments in Taiwan

> 國立高雄科技大學 資訊工程系 畢業專題 · NKUST CSIE Capstone Project
> 發表於 **ITAOI 2024**：〈BERT 為基礎之兒少傷害判決書分類器建置技術〉

利用自然語言處理（NLP），將司法院公開的兒少相關刑事判決書自動分成五大類：**虐待、毒品、性剝削／性侵害、經濟剝削、其他**。這項分類原本需要大量人工閱讀。
This project uses NLP to sort Taiwanese criminal judgments involving children and juveniles into five harm categories. That triage step used to need a lot of manual reading.

---

## 目錄 · Contents

1. [研究背景與動機 · Motivation](#1-研究背景與動機--motivation)
2. [任務定義 · Task Definition](#2-任務定義--task-definition)
3. [系統流程 · System Pipeline](#3-系統流程--system-pipeline)
4. [資料集 · Dataset](#4-資料集--dataset)
5. [資料前處理與標註 · Preprocessing & Labeling](#5-資料前處理與標註--preprocessing--labeling)
6. [模型訓練 · Model Training](#6-模型訓練--model-training)
7. [實驗結果 · Results](#7-實驗結果--results)
8. [後續研究：GA 集成式分類器 · Future Work](#8-後續研究ga-集成式分類器--future-work)
9. [專案程式 · Code Overview](#9-專案程式--code-overview)
10. [環境與執行 · Setup & Usage](#10-環境與執行--setup--usage)
11. [成果發表與致謝 · Publications & Acknowledgments](#11-成果發表與致謝--publications--acknowledgments)

---

## 1. 研究背景與動機 · Motivation

- 兒少傷害案件持續發生。在台灣的性侵害被害人中，有高達六成是兒童與青少年；教育部 111 年校園性騷擾事件中，「生對生」占了約 80%。
- 要從判決書找出犯罪樣態、關鍵證據與危險因素，第一步是**蒐集並分類大量判決書**。這一步全靠人工，非常耗時。
- 台灣法官人數有限（2023 年底約 2,196 人），兒少保護實務人力也長期不足。

**目標**：建立一個自動分類器，把「讀完判決書再歸類」這一步交給模型處理，讓研究人員與實務工作者能更快聚焦在分析本身。

> **Goal:** automate the manual "read and categorize" step, so researchers and child-protection workers can spend their time on analysis instead of triage.

---

## 2. 任務定義 · Task Definition

| 項目 Item | 說明 Description |
| --- | --- |
| 任務類型 Task | 單標籤、五類別的中文長文本分類 (single-label, 5-class Chinese long-document classification) |
| 輸入 Input | 一份判決書全文 (`.txt`)：主文、事實、理由等 |
| 輸出 Output | 下列五個類別之一 |
| 模型 Model | `BertForSequenceClassification` (`bert-base-chinese`) |
| 評估指標 Metrics | Accuracy、Precision、Recall、F1-score (per-class / macro / weighted) |

| 類別 Label | 中文 | 典型關鍵詞 Typical keywords |
| --- | --- | --- |
| `Abuse` | 虐待 | 虐待、家暴、對兒童犯傷害罪 |
| `Drug` | 毒品 | 毒品、藥事法、禁藥、安非他命 |
| `Sex_assault` | 性剝削／性侵害 | 猥褻、強制性交、性騷擾、性侵害、性剝削 |
| `Economic_assault` | 經濟剝削 | 經濟剝削、詐欺、詐騙、洗錢、車手、強盜、偷竊、恐嚇取財 |
| `Others` | 其他 | 未命中上述任何類別 |

---

## 3. 系統流程 · System Pipeline

![System pipeline](docs/images/pipeline-overview.png)

整體架構分為兩個階段 · The pipeline has two phases:

**Phase 1：兒少傷害文件擷取與處理 (Document acquisition)**
1. 以 Selenium 自動操作[司法院裁判書系統](https://judgment.judicial.gov.tw/FJUD/default.aspx)，用關鍵字「兒童及少年福利與權益保障法」與「兒童及少年性剝削防制條例」查詢，再逐一切換各法院的結果頁。
2. 爬蟲讀取每筆標題時，用正規表示法檢查**裁判字號**，排除上訴、抗告、程序事由、附帶民事等案件（詳見[第 5 節](#5-資料前處理與標註--preprocessing--labeling)）。
3. 以 BeautifulSoup 擷取判決書全文，每篇存成一個 `.txt`。人工排除內容重複的案件後，得到 **14,531 篇**判決書。

**Phase 2：兒少傷害判決書分類模型建置 (Model building)**
1. **五類標註**：依案由與關鍵詞規則把判決書分進五個類別資料夾，再人工檢查。
2. **斷詞斷句**：先用 BERT tokenizer，再用 Jieba 搭配**自定義法律字典** (`dict.txt`) 與**累贅詞表** (`skip.txt`) 斷詞，用來找出各類別的特徵關鍵詞。
3. **BERT 微調**：每個類別的前 60% 作為訓練集，微調 `bert-base-chinese`。
4. **測試與評估**：用每個類別後 40% 的資料評估模型。

> 圖表原始檔（HTML/SVG）放在 [`docs/diagrams/`](docs/diagrams)，以 [diagram-design](https://github.com/cathrynlavery/diagram-design) skill 繪製。
> Diagram sources live in `docs/diagrams/` and were drawn with the diagram-design skill.

---

## 4. 資料集 · Dataset

**資料來源 Source**：司法院法學資料檢索系統 (Judicial Yuan Law & Regulations Retrieval System)
**裁判期間 Period**：民國 107/01/01 – 112/12/31 (2018-01-01 – 2023-12-31)
**範圍 Scope**：僅限刑事案件、地方法院第一審，不含上訴審 (criminal cases, district-court first instance only)

| 查詢關鍵字 Query | 查詢結果 Raw hits | 篩選後 After filtering |
| --- | ---: | ---: |
| 兒童及少年福利與權益保障法 (Child & Youth Welfare Act) | 39,024 | 10,993 |
| 兒童及少年性剝削防制條例 (Child & Youth Sexual Exploitation Prevention Act) | 5,709 | 3,538 |
| **合計 Total** | **44,733** | **14,531** |

各類別數量與訓練／測試切分 · Class distribution and train/test split:

| 類別 Label | 總數 Total | 訓練 Train (60%) | 測試 Test (40%) |
| --- | ---: | ---: | ---: |
| `Sex_assault` | 5,882 | 3,529 | 2,352 |
| `Others` | 3,370 | 2,022 | 1,348 |
| `Economic_assault` | 3,309 | 1,985 | 1,323 |
| `Abuse` | 1,089 | 653 | 435 |
| `Drug` | 881 | 528 | 352 |
| **Total** | **14,531** | **8,717** | **5,810** |

> 切分方式：每個類別依檔名編號排序，前 60% 為訓練集，後 40% 為測試集（未隨機打亂）。
> Split: within each class, files are sorted by their numeric filename; the first 60% go to training and the last 40% to testing (no shuffling).

資料明顯**不平衡**：`Abuse` 與 `Drug` 的樣本數只有 `Sex_assault` 的 1/5 到 1/7，這也反映在後面的實驗結果上。
The dataset is clearly **imbalanced**: `Abuse` and `Drug` have only 1/5–1/7 as many samples as `Sex_assault`, and the results reflect this.

---

## 5. 資料前處理與標註 · Preprocessing & Labeling

### 5.1 裁判字號篩選 · Case-number filtering

爬蟲讀取每筆結果時，會用正規表示法檢查標題中的字號，**排除**下列字別的案件。這些多半是上訴、抗告審、程序事由、損害賠償等，不符合研究範圍：

```python
pattern = r'(?:審|調|補|促|抗|消|更|上|續|救|他|聲|附民)\s字'
```

### 5.2 關鍵詞分類規則 · Keyword labeling rules

先人工分類一小部分判決書，用 Jieba 斷詞找出各類別的代表關鍵詞，再用下列規則**依優先順序**把其餘判決書分進五個資料夾 (`classfy_check.py`)，最後人工複查：

![Labeling rules](docs/images/labeling-rules.png)

> 例如一份同時出現「詐欺」與「性剝削」的判決書會被歸為 `Economic_assault`，因為經濟剝削規則最先比對。
> A judgment mentioning both fraud and sexual exploitation lands in `Economic_assault`, because that rule is checked first.

### 5.3 自定義字典 · Custom dictionaries

市面上沒有現成的判決書法律專業字典，所以我們一邊看斷詞結果、一邊手動建立兩份字典：

| 字典 Dictionary | 用途 Purpose | 範例 Examples |
| --- | --- | --- |
| `dict.txt` 法律專有名詞 | 讓 Jieba 把法律術語當成一個完整詞 | 易科罰金、服勞役、性騷擾、藥事法、保護管束、有期徒刑、法定代理人、乘機性交罪、妨害性自主、兒童及少年福利與權益保障法 … |
| `skip.txt` 累贅詞（停用詞） | 斷詞後略過的標點符號與連接詞 | 『 』 ## 的 甲 乙 丙 依 因 認 第 按 查 就 其 應 之 項 條 與 等 及 … UNK |

斷詞流程：`BertTokenizer.tokenize()` → 接回字串 → `jieba.lcut()`（載入 `dict.txt`）→ 移除 `skip.txt` 中的詞與純數字。

---

## 6. 模型訓練 · Model Training

| 參數 Hyper-parameter | 值 Value |
| --- | --- |
| 預訓練模型 Pre-trained model | `bert-base-chinese` |
| 分類頭 Head | `BertForSequenceClassification`, `num_labels=5` |
| 最大長度 Max length | 512 tokens（超過的部分截斷 truncated） |
| Optimizer | AdamW, lr = `3e-5`, weight decay = `0.01` |
| Batch size | 16 |
| 梯度累積 Gradient accumulation | 3 steps |
| Epochs | 3 |
| 訓練／測試 Train / Test | 60% / 40% (per class) |

> 判決書通常遠長於 512 tokens，模型只看得到每篇開頭的部分（通常包含主文與事實），這是目前方法的限制之一。
> Judgments are usually far longer than 512 tokens, so the model only sees the beginning of each document (usually the holding and the facts). This is one limitation of the current approach.

---

## 7. 實驗結果 · Results

**Overall (test set, 5,810 judgments)**

| Accuracy | Recall (weighted) | F1-score (weighted) |
| :---: | :---: | :---: |
| **0.8435** | **0.8435** | **0.8429** |

**Per-class report**

| 類別 Label | Precision | Recall | F1-score | Support |
| --- | :---: | :---: | :---: | ---: |
| `Abuse` | 0.72 | 0.73 | 0.73 | 435 |
| `Drug` | 0.65 | 0.65 | 0.65 | 352 |
| `Sex_assault` | 0.91 | 0.92 | **0.91** | 2,352 |
| `Economic_assault` | 0.93 | 0.72 | 0.82 | 1,323 |
| `Others` | 0.77 | 0.92 | 0.84 | 1,348 |
| **Macro avg** | 0.80 | 0.79 | 0.79 | 5,810 |
| **Weighted avg** | 0.85 | 0.84 | 0.84 | 5,810 |

**觀察 Observations**
- `Sex_assault` 的 F1 最高 (0.91)；`Economic_assault` 與 `Others` 也都在 0.8 以上。
- `Abuse` (0.73) 與 `Drug` (0.65) 明顯較低，主因是這兩類的訓練資料遠少於其他類別。
- `Economic_assault` 的 precision 很高 (0.93) 但 recall 只有 0.72，代表有不少經濟剝削案件被分到其他類別。

> `Sex_assault` performs best (F1 0.91). The minority classes `Abuse` and `Drug` lag behind because they have far fewer training samples. This motivates the ensemble work below.

訓練好的模型 · Trained model weights：[Google Drive](https://drive.google.com/file/d/1QlZQnKM218M0082YN-puNh2KRh62cKzg/view?usp=sharing)

---

## 8. 後續研究：GA 集成式分類器 · Future Work

單一分類器對少數類別的效果有限。因此後續研究提出**以遺傳演算法 (GA) 最佳化的集成式分類器**：分別訓練 BERT、NN、CNN 三個模型，再用 GA 搜尋每個模型對每個類別的投票權重。

![GA ensemble optimization](docs/images/ga-ensemble.png)

- **染色體編碼 Chromosome**：`[W¹_Abuse, W²_Abuse, W³_Abuse, …, W¹_Others, W²_Others, W³_Others]`，共 3 個模型 × 5 個類別 = 15 個權重。
- **適應度函數 Fitness**：`f(C_q) = max(F1-score)`，也就是以集成後的 F1-score 為最佳化目標。
- **演化流程**：適應度評估 → 檢查終止條件 → 選擇與交叉 → 突變 → 產生下一代，重新加權集成並評估。

其他規劃中的方向 · Other planned directions：
- **群聚與法官行為分析**：用 BERT 詞向量配合 K-means／決策樹，依法官姓名、案由與判決結果分析不同法官的判決樣態與關鍵證據。
- **NER 自動建字典**：用命名實體辨識（人名、犯罪類型、刑期、刑罰形式等）取代手動維護法律字典。

---

## 9. 專案程式 · Code Overview

| 檔案 File | 功能 Description |
| --- | --- |
| [`Web Crawler/document_Welfare.py`](Web%20Crawler/document_Welfare.py) | 爬蟲：查詢「兒童及少年福利與權益保障法」，篩選字號後下載判決書全文 |
| [`Web Crawler/document_Sex.py`](Web%20Crawler/document_Sex.py) | 爬蟲：查詢「兒童及少年性剝削防制條例」，邏輯同上 |
| [`classfy_check.py`](classfy_check.py) | BERT tokenizer + Jieba 斷詞，依關鍵詞優先順序把判決書移到五個類別資料夾 |
| [`modeltrain.py`](modeltrain.py) | 載入資料（60/40 切分）、微調 BERT、儲存模型並輸出 classification report |
| [`Custom dictionary/dict.txt`](Custom%20dictionary/dict.txt) | 自定義法律專有名詞字典 |
| [`Custom dictionary/skip.txt`](Custom%20dictionary/skip.txt) | 累贅詞（停用詞）表 |

> 判決書資料集與訓練好的模型因檔案太大，沒有放在此 repo；模型可從[第 7 節](#7-實驗結果--results)的 Google Drive 連結下載。
> The judgment dataset and trained model are not included in this repo because of their size; the model is available from the Google Drive link in Section 7.

資料夾結構 · Data layout：

```
Abuse/              1.txt, 2.txt, ...   # 每篇判決書一個 txt
Drug/
Economic_assault/
Others/
Sex_assault/
dict.txt            # 從 Custom dictionary/ 複製過來
skip.txt
```

---

## 10. 環境與執行 · Setup & Usage

**需求 Requirements**：Python 3.11、Chrome（爬蟲用）

```bash
pip install torch transformers scikit-learn jieba tqdm \
            selenium webdriver-manager beautifulsoup4 requests \
            matplotlib wordcloud
```

```bash
# 1. 爬取判決書 Crawl judgments
python "Web Crawler/document_Welfare.py"
python "Web Crawler/document_Sex.py"

# 2. 斷詞並依關鍵詞分類 Segment & label by keyword rules
python classfy_check.py

# 3. 訓練與評估 Train & evaluate
python modeltrain.py
```

> `modeltrain.py` 中的模型儲存路徑是寫死的 Windows 路徑，執行前請先改成自己的路徑；`classfy_check.py` 會從目前資料夾讀取 `dict.txt` 與 `skip.txt`。
> The model save path in `modeltrain.py` is a hard-coded Windows path; change it before running. `classfy_check.py` reads `dict.txt` and `skip.txt` from the working directory.

---

## 11. 成果發表與致謝 · Publications & Acknowledgments

**論文 Paper**
- 陳俊豪、毛煒鈞、陳思雅、梁富文，〈BERT 為基礎之兒少傷害判決書分類器建置技術〉，*ITAOI 2024*。

**海報 Posters**
- *Utilizing Clustering and Classification to Analyze Children Protection Crime Patterns*: Chun-Hao Chen, Wei-Jun Mao
- *Ensemble Classifier Optimization for Child Protection Judgements Based on Genetic Algorithm*: Chun-Hao Chen, Wei-Jun Mao, Yu-Chieh Chang

**單位 Affiliations**：國立高雄科技大學資訊工程系；高雄醫學大學公共衛生學系

**致謝 Acknowledgments**
- 國科會計畫 NSTC 111-2221-E-992-088-MY2
- 國立高雄科技大學教務處教學發展中心「專題導向學習」計畫 (Project-based Learning, Center for Teaching and Learning Development, NKUST)

> ⚠️ 本專案資料皆來自司法院公開判決書，僅供學術研究使用；判決書中的當事人資訊已由司法院去識別化。
> All data comes from publicly released, de-identified court judgments and is for academic research only.
