# scrub_robot：手術器械遞交系統

## 安裝（Ubuntu）
    sudo apt install python3-tk portaudio19-dev espeak-ng mpg123 fonts-noto-cjk
    python3 -m venv ~/.venv && source ~/.venv/bin/activate
    pip install -r requirements.txt

權重不在 git 裡，請把 `V13_best.pt` 放進 `models/`。
手部模型與語音模型第一次執行會自動下載。

## 執行
    python main.py              # 正式執行
    python main.py --mock       # 滑鼠當掌心、假器械
    python main.py --selftest   # 流程自我測試
    python main.py --mic-test   # 麥克風測試

空白鍵 = 腳踏，ESC = 軟體急停。參數都在 `scrub_robot/config.py`。