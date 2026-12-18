# 家庭用電與環境預測（迴歸競賽）

臺大 115-1「機器學習工程應用與技法」個人競賽 [ntu-115-1-ml-learning-tech-reg-game](https://www.kaggle.com/competitions/ntu-115-1-ml-learning-tech-reg-game)。用 200 戶住宅 1–9 月的半小時紀錄，預測第四季的室內溫度與冷氣、暖氣、風扇耗能。最終提交 S24 的 Public 加權 MAE 為 1.46556，較基準 1.87264 降低 21.7%。Private 排行榜最終為第 1 名（加權 MAE 1.54184）；計入 Private 的是 S24 把平均次數加倍的版本（50 個神經網路、11 次樹模型，Public 1.46560），S24 本身的 Private 為 1.54255。

| 內容 | 位置 |
| --- | --- |
| 競賽報告 | [hvac_competition_report.pdf](hvac_competition_report.pdf)（LaTeX 原稿在 [report-source](report-source/)） |
| 12/18 課堂分享 | [簡報 PDF](slides/hvac_sharing.pdf) |
| 實驗程式與逐輪紀錄 | [reproduction/](reproduction/)、[OPTIMIZATION.md](reproduction/OPTIMIZATION.md) |
| 重現兩份最終提交 | [重現指引](reproduction/README.md)：由官方資料與 [Release repro-v1](https://github.com/CdyTim630/mle-hvac-regression/releases/tag/repro-v1) 的模型輸出重建，並核對 SHA-256 |
| 合成資料示範 | 下方「暖氣用量的季節驗證」 |

做法重點：

1. **對準 MAE**：耗能拆成「是否運轉」與「正值分位數」，風扇另外處理 0、5、30 三個固定值，從混合分布取中位數。
2. **讓驗證像測試**：134 戶沒有冬季標籤。在訓練資料中模擬缺少冬季歷史的情況，量出外推偏差，再以第二階段模型修正。
3. **平均不同模型**：樹模型與神經網路逐量混合，暖氣模型多次擬合後取平均。

只使用競賽提供的檔案，沒有外部資料。repo 不含原始競賽資料，請由 Kaggle 下載。

## 暖氣用量的季節驗證（合成資料示範）

九月的驗證結果，能告訴我們多少冬季表現？這個範例用合成住宅資料比較兩種暖氣負載預測方法。第一種直接用樹模型預測用量。第二種先依室外溫度與室內設定溫度的差估出暖氣用量，再用同一種樹模型預測殘差。

### 執行

使用 Python 3.12。在本目錄執行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py
```

### 切分與結果

每個切分內，兩個模型使用相同的訓練列、驗證列與樹模型參數。冬季回溯刻意以暖季擬合再測寒季，用於量測季節外推。

| 驗證 | 訓練月份 | 評估月份 | 直接預測 MAE ↓ | 暖氣基準＋殘差 MAE ↓ |
| --- | --- | --- | ---: | ---: |
| 四月向前 | 1–3 月 | 4 月 | 1.479 | 0.190 |
| 九月向前 | 1–8 月 | 9 月 | 0.088 | 0.084 |
| 冬季回溯 | 4–9 月 | 1–3 月 | 4.068 | 0.375 |

九月兩法接近。冬季出現訓練中少見的低溫時，這組合成資料裡帶有暖氣基準的模型誤差較小。合成器預先設定低溫會增加暖氣負載，因此這個實驗只說明驗證切分如何影響觀察到的結果。

程式只示範單一暖氣目標，資料及數值皆為合成，旨在重現表中的實驗。
