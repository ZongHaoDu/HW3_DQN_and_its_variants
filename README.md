# HW3_DQN_and_its_variants

本專案探討並實作了深度 Q 網路 (Deep Q-Network, DQN) 及其多種先進的變體架構。透過在一個 4x4 的 Gridworld (網格世界) 環境中進行訓練與測試，我們逐步將基礎的 DQN 演化為具備多種頂尖強化學習優化技術的進階模型。

## 📁 目錄結構與專案階段

本專案依照實驗階段分為多個資料夾，每個資料夾皆包含了獨立的訓練腳本與中英雙語版本的分析報告。

### `Original_code/` (原始程式碼)
- 包含環境建構的基礎檔案 (`Gridworld.py`, `GridBoard.py`)。
- 包含了教科書範例的 Jupyter Notebook (`Ch3_book.ipynb`)。

### `3-1/` 基礎 DQN 與經驗回放 (Experience Replay)
- **實作內容**：建構了最基礎的神經網路大腦，並導入了「經驗回放緩衝區 (Experience Replay Buffer)」，以解決神經網路在連續學習中的災難性遺忘問題。
- **檔案**：`run_dqn.py`、`understanding_report.md` (與其中文版 `_zh.md`)。

### `3-2/` Double DQN 與 Dueling DQN
- **實作內容**：
  - **Double DQN**：將動作選擇 (Action Selection) 與價值評估 (Value Evaluation) 解耦，成功消除了基礎 DQN 中常見的高估偏差 (Overestimation Bias)。
  - **Dueling DQN**：將神經網路拆分為「狀態價值 (Value)」與「動作優勢 (Advantage)」雙資料流，大幅提升了模型學習狀態重要性的效率。
- **檔案**：`run_double_dqn.py`、`run_dueling_dqn.py`、`report_3_2.md`。

### `3-3/` Keras 轉移與進階優化 (Keras Migration)
- **實作內容**：將原本基於 PyTorch 的模型重寫為 **Keras (TensorFlow)** 架構，並加入了兩種維持訓練穩定的進階優化技巧：
  - **梯度裁剪 (Gradient Clipping)**：防止梯度爆炸損壞網路權重。
  - **學習率排程 (Learning Rate Scheduling)**：使用指數衰減讓模型在訓練後期能進行更細微的收斂。
- **檔案**：`run_keras_dqn.py`、`report_3_3.md`。

### `3-4/` 微型 Rainbow DQN (Mini-Rainbow)
- **實作內容**：整合了 5 項頂尖的強化學習技術，打造出威力強大的綜合型架構：
  1. Double Q-Learning
  2. Dueling Networks
  3. 多步學習 (Multi-step Returns, $N=3$)
  4. 優先經驗回放 (Prioritized Experience Replay, PER)
  5. 噪音網路 (Noisy Nets) —— 取代傳統的 $\epsilon$-greedy 探索機制。
- **檔案**：`run_rainbow_dqn.py`、`report_3_4.md`。

## 🚀 如何執行

請確保您的環境中安裝了 `numpy`、`torch` (PyTorch) 以及 `tensorflow` (Keras)。

進入各個子資料夾後，直接使用 Python 執行腳本即可開始訓練與測試。例如，要執行 Dueling DQN：

```bash
cd 3-2
python run_dueling_dqn.py
```

每次訓練結束後，程式會自動使用 1,000 場隨機配置的 Gridworld 遊戲來測試模型，並輸出最終的勝率。

## 📝 執行紀錄與報告
所有的技術分析與實驗結果討論都記錄在各資料夾的 `report_*.md` (英文版) 與 `report_*_zh.md` (中文版) 檔案中。此外，專案根目錄的 `log.md` 完整記載了專案從無到有的所有指令執行歷程。