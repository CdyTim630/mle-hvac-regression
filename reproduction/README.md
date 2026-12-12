# 重現 HVAC 最終兩份提交

從已保存的暖氣集成、校準機率、十月風扇輸出及前一輪室溫與冷氣預測開始，重新執行 S24 的暖氣與風扇鏈，再套用備選的近期風扇設定。輸出的 A.csv、B.csv 須通過正式提交檔的 SHA-256 比對。

## 官方資料與重播封裝

在本目錄操作。先將 [Kaggle 官方資料](https://www.kaggle.com/competitions/ntu-115-1-ml-learning-tech-reg-game/data) 的 train.csv、test.csv、sample_submission.csv 放在 ntu-115-1-ml-learning-tech-reg-game/。程式依 [資料清單](data-manifest.json) 檢查雜湊。原始競賽資料由 Kaggle 提供。

從 [Release repro-v1](https://github.com/CdyTim630/mle-hvac-regression/releases/tag/repro-v1) 下載封裝及雜湊清單。[查看封裝檔案清單](replay-files.txt)。

~~~bash
gh release download repro-v1 -R CdyTim630/mle-hvac-regression -p hvac-s24-replay.tar.gz -p SHA256SUMS
grep '  hvac-s24-replay.tar.gz$' SHA256SUMS | shasum -a 256 -c -
tar -xzf hvac-s24-replay.tar.gz
~~~

## 執行

原環境為 macOS Apple Silicon、Python 3.12。需要 zsh。macOS 如缺少 LightGBM 所需的 OpenMP，先執行 brew install libomp。

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-replay.txt
.venv/bin/python replay_final.py
~~~

輸出寫至 replayed/。程式由官方 CSV 建立資料快取，用已保存的模型輸出重建最終兩份提交。各輪訓練與特徵程式可參考 experiments/、[OPTIMIZATION.md](OPTIMIZATION.md) 和 [PDF 報告](../hvac_competition_report.pdf) 第 10 節。重播驗證涵蓋最終兩份提交。較早的歷史提交與從頭重訓的逐位元相同性尚未驗證。

## 編譯報告

在 [report-source](../report-source/) 解開 Release 的 report-fonts.tar.gz，再執行：

~~~bash
mkdir -p build
latexmk -xelatex -outdir=build hvac_competition_report.tex
~~~
