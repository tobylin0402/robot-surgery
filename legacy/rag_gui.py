# -*- coding: utf-8 -*-
"""
rag_gui.py：RAG 語音問答測試視窗（GUI 版的 rag_sim.py；不開攝影機、不動手臂）
=========================================================================
按住「按住說話」按鈕（或按住空白鍵）說話，放開就辨識 → 判斷是口令、問句還是聊天 → 回答並唸出來。
LLM 回答是串流的：每產生一句就馬上唸，畫面標出第一句花了幾秒（這就是體感延遲）。
也可以在下方輸入框打字測試。

執行（在 robot-surgery 資料夾、已啟用 .venv）：
    python rag_gui.py
    python rag_gui.py --no-llm      # 不呼叫 Ollama，直接唸 SOP 最相關那段
    RAG_IME=1 python rag_gui.py     # Linux：保留輸入法（新酷音），可以在輸入框打中文；這時請用滑鼠按住按鈕說話

Linux 修改（Ubuntu）：
  * 建立 Tk 視窗前先關掉輸入法（XMODIFIERS），否則按住空白鍵會被新酷音攔截拿去選字
  * 介面不用彩色 emoji（Ubuntu 22.04 的 Tk 畫彩色 emoji 會 X Error BadLength 直接閃退）
"""
import os
import sys

# Linux：一定要在 import tkinter／建立 Tk 視窗之前設定才有效
# （主程式 v5 也有設，但 rag_gui 是先建視窗才載入 v5，那時已經太晚）
if sys.platform.startswith("linux") and os.getenv("RAG_IME", "0") != "1":
    os.environ["XMODIFIERS"] = "@im=none"

import argparse
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rag_sim            # noqa: E402  （route、load_main 共用）
import surgical_rag       # noqa: E402
from surgical_rag import SurgicalRAG, text_is_english  # noqa: E402

BG, PANEL, FG, ACCENT = "#1e1e1e", "#252a31", "#e6e6e6", "#4fc3f7"
KIND_COLOR = {"口令": "#ffb74d", "問句→RAG": "#81c784", "清點問題": "#4fc3f7", "聽不懂": "#e57373", "聊天→LLM": "#ce93d8"}
FONT = "Microsoft JhengHei" if sys.platform == "win32" else "Noto Sans CJK TC"
# 按鈕文字（不放圖示：Linux 舊版 Tk 畫彩色 emoji 會閃退）
TALK_IDLE = "按住說話（或按住空白鍵）"
TALK_REC = "收音中…放開結束"
TALK_BUSY = "辨識中…"


class RagGui(tk.Tk):
    def __init__(self, main_path, use_llm=True):
        super().__init__()
        self.title("RAG 語音問答測試（不動手臂）")
        self.configure(bg=BG)
        self.geometry("980x720")
        self.ui_q = queue.Queue()
        self.recording = False
        self._release_job = None
        self.busy = False

        self.m = rag_sim.load_main(main_path)
        self.rag = SurgicalRAG(use_llm=use_llm)
        self.speaker = self.m.Speaker(log=lambda *a: None)
        self._build()
        self._log(f"主程式口令解析：{os.path.basename(main_path)}｜SOP {len(self.rag.chunks)} 段（{self.rag.sop_dir}）", "dim")
        if use_llm:
            surgical_rag.warmup(log=lambda msg: self.ui_q.put((self._log, (msg, "dim"))))
            self._log("LLM：Ollama 預熱中（沒開會自動改唸 SOP 原文）", "dim")
        else:
            self._log("LLM：關閉（直接唸 SOP 原文）", "dim")

        self.voice = self.m.VoiceWorker(post=lambda f, *a: self.ui_q.put((f, a)), on_result=self._on_voice,
                                        log=lambda msg, tag=None: self.ui_q.put((self._log, (f"[語音] {msg}", "dim"))))
        self.voice.start()
        self.bind_all("<KeyPress-space>", self._key_down)
        self.bind_all("<KeyRelease-space>", self._key_up)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(50, self._poll)

    # ------------------------------------------------------------------ 版面
    def _build(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=12, pady=(12, 6))
        self.status_var = tk.StringVar(value="語音模型載入中…（第一次約 10～30 秒）")
        tk.Label(top, textvariable=self.status_var, bg=BG, fg="#ffd54f", font=(FONT, 11), anchor="w").pack(fill="x")
        self.level = ttk.Progressbar(top, maximum=60, length=300)
        self.level.pack(fill="x", pady=(6, 0))

        self.talk = tk.Button(self, text=TALK_IDLE, font=(FONT, 20, "bold"),
                              bg="#37474f", fg="white", activebackground="#c62828", activeforeground="white",
                              relief="flat", height=2, cursor="hand2")
        self.talk.pack(fill="x", padx=12, pady=6)
        self.talk.bind("<ButtonPress-1>", lambda e: self._start())
        self.talk.bind("<ButtonRelease-1>", lambda e: self._stop())

        row = tk.Frame(self, bg=BG)
        row.pack(fill="x", padx=12, pady=(0, 6))
        tk.Label(row, text="或打字：", bg=BG, fg=FG, font=(FONT, 11)).pack(side="left")
        self.entry = tk.Entry(row, font=(FONT, 13), bg="#3c3c3c", fg=FG, insertbackground=FG, relief="flat")
        self.entry.pack(side="left", fill="x", expand=True, ipady=4)
        self.entry.bind("<Return>", lambda e: self._typed())
        tk.Button(row, text="送出", command=self._typed, bg="#3c3c3c", fg=FG, relief="flat",
                  font=(FONT, 11), padx=14).pack(side="left", padx=(6, 0))

        tips = ("試試：持針器要怎麼夾針｜銳器要放在哪裡｜清點不符怎麼辦｜剪刀都回來了嗎｜"
                "你好｜今天天氣好嗎｜剪刀｜不是剪刀，要麥克筆（口令只顯示判斷，不會動手臂）")
        tk.Label(self, text=tips, bg=BG, fg="#9e9e9e", font=(FONT, 10), anchor="w", wraplength=940,
                 justify="left").pack(fill="x", padx=12)

        self.out = tk.Text(self, bg=PANEL, fg=FG, font=(FONT, 12), relief="flat", wrap="word", padx=10, pady=8)
        self.out.pack(fill="both", expand=True, padx=12, pady=(6, 12))
        self.out.tag_config("dim", foreground="#8a8a8a", font=(FONT, 10))
        self.out.tag_config("you", foreground="#ffffff", font=(FONT, 14, "bold"))
        self.out.tag_config("say", foreground="#ffd54f", font=(FONT, 14))
        self.out.tag_config("err", foreground="#e57373")
        for k, c in KIND_COLOR.items():
            self.out.tag_config(k, foreground=c, font=(FONT, 12, "bold"))
        self.out.config(state="disabled")

    def _log(self, text, tag=None):
        self.out.config(state="normal")
        self.out.insert("end", text + "\n", tag or ())
        self.out.see("end")
        self.out.config(state="disabled")

    # ------------------------------------------------------------------ 收音（按住說話）
    def _key_down(self, e):
        if e.widget is self.entry:              # 在輸入框打字時，空白鍵就是空白
            return None
        if self._release_job is not None:       # 鍵盤自動重複：放開後馬上又按下 → 當作沒放開
            self.after_cancel(self._release_job)
            self._release_job = None
            return "break"
        self._start()
        return "break"

    def _key_up(self, e):
        if e.widget is self.entry:
            return None
        self._release_job = self.after(60, self._stop)
        return "break"

    def _start(self):
        if self.recording or not self.voice.ready():
            if not self.voice.ready():
                self._log(f"語音還不能用：{self.voice.status_msg}", "err")
            return
        self.recording = True
        self.talk.config(text=TALK_REC, bg="#c62828")
        self.voice.start_recording()

    def _stop(self):
        self._release_job = None
        if not self.recording:
            return
        self.recording = False
        self.talk.config(text=TALK_BUSY, bg="#455a64")
        self.voice.stop_recording(self.m.REC_TAIL_SEC)

    def _on_voice(self, res):
        self.talk.config(text=TALK_IDLE, bg="#37474f")
        if not res.get("ok"):
            self._log(f"\n聽不清楚：{res.get('reason', '')}（請按住說完整句話再放開）", "err")
            return
        conf = res.get("conf") or 0.0
        self._log(f"\n你說：{res['text']}", "you")
        note = f"  信心 {conf * 100:.0f}%"
        if conf < self.m.VOICE_CONF_MIN:
            note += f"（低於門檻 {self.m.VOICE_CONF_MIN * 100:.0f}%，主程式會請醫師再說一次）"
        self._log(note, "dim")
        self._process(res["text"])

    def _typed(self):
        t = self.entry.get().strip()
        if not t:
            return
        self.entry.delete(0, "end")
        self._log(f"\n你打：{t}", "you")
        self._process(t)

    # ------------------------------------------------------------------ 判斷＋回答（背景執行，畫面不卡）
    def _process(self, text):
        if self.busy:
            self._log("  上一題還在回答，請稍等", "err")
            return
        self.busy = True
        self._log("  處理中…", "dim")

        lang = "en" if text_is_english(text) else "zh"
        t0 = time.time()

        def on_sentence(sent):                  # LLM 一產生一句就唸、就顯示，不等整段
            self.speaker.say(sent, lang)
            self.ui_q.put((self._log, (f"  {sent}    (+{time.time() - t0:.1f} 秒)", "say")))

        def job():
            try:
                kind, say, detail, streamed = rag_sim.route(self.m, self.rag, text, on_sentence)
            except Exception as e:  # noqa: BLE001
                kind, say, detail, streamed = "聽不懂", f"錯誤：{e}", "", False
            self.ui_q.put((self._show, (text, kind, say, detail, time.time() - t0, streamed)))

        threading.Thread(target=job, daemon=True).start()

    def _show(self, text, kind, say, detail, sec, streamed=False):
        self.busy = False
        self._log(f"  判斷：{kind}", kind)
        if not streamed:                        # 串流的答案已經一句句顯示、唸過了
            self._log(f"  回覆：{say}", "say")
            if kind != "口令":
                self.speaker.say(say, "en" if text_is_english(text) else "zh")
        self._log(f"  {detail}（共 {sec:.1f} 秒）", "dim")

    # ------------------------------------------------------------------ 主迴圈
    def _poll(self):
        try:
            while True:
                f, a = self.ui_q.get_nowait()
                f(*a)
        except queue.Empty:
            pass
        v = self.voice
        if v.status == "ready":
            self.status_var.set(f"✅ {v.status_msg}")
        elif v.status == "fail":
            self.status_var.set(f"❌ {v.status_msg}（仍可打字測試）")
        self.level["value"] = max(0.0, min(60.0, v.level_dbfs + 70.0))
        self.after(50, self._poll)

    def _close(self):
        try:
            self.voice.stop()
            self.speaker.stop()
        except Exception:  # noqa: BLE001
            pass
        self.destroy()


def main():
    ap = argparse.ArgumentParser(description="RAG 語音問答測試視窗")
    default_main = next((os.path.join(HERE, f) for f in ("VoicePlam_Gear_v5.py", "VoicePlam_Gear_v4.py")
                         if os.path.exists(os.path.join(HERE, f))), "VoicePlam_Gear_v4.py")
    ap.add_argument("--main", default=default_main)
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    RagGui(a.main, use_llm=not a.no_llm).mainloop()


if __name__ == "__main__":
    main()
