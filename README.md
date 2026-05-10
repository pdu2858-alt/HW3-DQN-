# 深度強化學習作業三 (HW3) - Deep Q-Network (DQN) 演算法實作與比較

本資料夾為深度強化學習的第三次作業，主要在自定義的網格世界 (`Gridworld`) 環境中，逐步實作並比較各種 Deep Q-Network (DQN) 及其改良演算法。專案從基礎的 DQN 出發，並進階探討了 Dueling DQN、Double DQN，以及引入 Noisy Nets 的 Rainbow DQN 架構，並結合 `PyTorch` 與 `PyTorch Lightning` 進行模型訓練與架構重構。

## 📁 目錄結構與檔案說明

### 1. 強化學習環境 (Environment)
* **`GridBoard.py`**：定義網格世界的底層資料結構、棋盤配置與視覺化顯示。
* **`Gridworld.py`**：實作完整的網格世界邏輯。包含玩家(Player)、目標(Goal)、陷阱(Pit)及牆壁(Wall)的互動與隨機初始化。負責計算 Action 後的 Reward（例如：到達目標得 +10 分，掉入陷阱扣 -10 分，一般移動扣 -1 分），並判斷遊戲是否結束。

### 2. 演算法實作 (Jupyter Notebooks)
這四份 Notebook 呈現了 DQN 演算法的逐步演進與改良過程：
* **`HW3-1.ipynb` (Deep Q-Learning)**
  * 使用原生的 PyTorch 實作基礎的 Deep Q-Network，並在 Gridworld 環境中進行訓練與測試。
* **`HW3-2.ipynb` (Dueling DQN)**
  * 導入 Dueling Network 架構，將輸出的 Q-value 分解為 State-Value (狀態價值) 與 Advantage (優勢函數)，以提高模型在面對多種動作選擇時的學習效率與穩定性。
* **`HW3-3.ipynb` (Dueling Double DQN - D3QN)**
  * 結合 Dueling 架構與 Double Q-Learning，並將程式碼架構遷移至 **PyTorch Lightning** (`LitD3QN`)。透過 Lightning 框架大幅簡化了 Target Network 的更新、Experience Replay Buffer 的資料讀取 (`RLDataset`) 以及訓練迴圈的管理。
* **`HW3-4.ipynb` (Rainbow DQN 簡化版)**
  * 在前述的 D3QN 基礎上，實作並加入了 **NoisyNet** (`NoisyLinear`)，透過在神經網路權重中加入雜訊來實現更有效的探索 (Exploration)，取代傳統的 $\epsilon$-greedy 策略，完成 Rainbow DQN 的部分核心功能 (`LitRainbowDQN`)。

### 3. 實驗紀錄與輔助文件
* **`dqn_1_loss_plot.pdf`**：DQN 模型訓練過程中的 Loss 變化折線圖。
* **`Gemini-PyTorch DQN 程式碼除錯.pdf`**：開發過程中使用 AI 工具輔助 PyTorch 程式碼除錯、解決 Bug 的紀錄文件。
* **`lightning_logs/` & `my_lightning_logs/`**：PyTorch Lightning 訓練時自動產生的紀錄資料夾，包含 TensorBoard logs 與模型權重 (Checkpoints)。
* **`__pycache__/`**：Python 執行時生成的快取資料夾。

## 🚀 執行方式
1. 請確保環境已安裝 `numpy`, `torch` (PyTorch), `pytorch_lightning` 等套件。
2. 依照順序或依個人需求開啟 `HW3-1.ipynb` ~ `HW3-4.ipynb`，即可依序執行並檢視各個 DQN 變體的訓練過程與成效。
3. 若需要修改環境難度或地圖大小，可直接修改 `Gridworld.py` 與 Notebook 中的參數設定。
