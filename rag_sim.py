# -*- coding: utf-8 -*-
"""
rag_sim.py：RAG 語音問答「外部模擬」（不開攝影機、麥克風、手臂；不改 v4）
=======================================================================
用 v4 真正的口令解析（parse_command），加上 surgical_rag.py 的問句判斷，
打字模擬醫師說的話，看系統會「當成手臂口令」還是「當成問題去查 SOP 回答」。
確認判斷和回答都 OK 之後，再把同樣的邏輯接進主程式（v5）。

用法（在 robot-surgery 資料夾、已啟用 .venv）：
    python rag_sim.py               # 打字互動，Ollama 有開就用 LLM 回答，沒開自動改抽取式
    python rag_sim.py --no-llm      # 不呼叫 Ollama，直接唸 SOP 最相關那段
    python rag_sim.py --demo        # 跑一批範例句子（口令＋問句混合）
    python rag_sim.py --speak       # 回答時用主程式同一套 TTS 唸出來（edge-tts／espeak）
    python rag_sim.py --voice       # 語音版：按 Enter 開始說話、再按 Enter 結束（用主程式同一套麥克風＋Breeze 辨識）
                                    # 回答會唸出來（等於自動加 --speak）
    python rag_sim.py --main VoicePlam_Gear_v4.py   # 指定要借用口令解析的主程式（預設 v5，沒有就用 v4）

判斷順序（之後接進主程式也照這個順序）：
  1. 準備手術／縫合／取消／不要 XX → 照原本口令（安全指令永遠優先）
  2. 問句（怎麼、如何、為什麼、哪裡、多少… / how, what, why…）→ 不動手臂
       ├ 清點類（還缺哪把、剪刀回來了嗎）→ 查即時清點紀錄（主程式的 InstrumentLedger）
       └ 做法類（持針器怎麼遞、銳器放哪）→ RAG：查 sop/*.md → LLM 一兩句話回答
  3. 其他 → 照原本口令（叫器械、改拿、拿走…）
  4. 不是口令、也不是 SOP 問題（「你好」「今天天氣好嗎」）→ 交給 Ollama 一般聊天（--no-llm 時照舊「沒有這個口令」）

LLM 回答是「串流」：每產生一句就先唸，畫面會顯示第一句花了多久（體感延遲）。
"""
import argparse
import importlib.util
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from surgical_rag import SurgicalRAG, question_kind, text_is_english  # noqa: E402

SAFE_FIRST = ("prep", "close", "cancel")   # 這些口令比問句優先（往安全方向）

DEMO = [
    "剪刀", "不是剪刀，要麥克筆", "取消", "拿走器械", "準備手術",
    "持針器要怎麼夾針", "銳器要放在哪裡", "清點不符怎麼辦", "手離開畫面會怎樣",
    "還缺哪一把", "剪刀都回來了嗎", "可以給我剪刀嗎",
    "How do I take back an instrument?", "scissors", "what should I do if the count is wrong",
    "今天天氣如何", "你好", "你是誰", "What's the weather like?",
]

# 模擬用的清點狀態（主程式裡會換成 InstrumentLedger 的即時資料）
FAKE_LEDGER = {"scissors": {"tray": 1, "surgeon": 1, "neutral": 0, "used": 0},
               "needle_nose_pliers": {"tray": 1, "surgeon": 0, "neutral": 0, "used": 1},
               "marker_pen": {"tray": 0, "surgeon": 0, "neutral": 1, "used": 0}}
PLACE_ZH = {"tray": "盤上", "surgeon": "醫師手上", "neutral": "中立區", "used": "已使用區"}


def load_main(path):
    """只匯入主程式的函式（不開 GUI）：parse_command、match_instruments、器械表"""
    spec = importlib.util.spec_from_file_location("vp_main", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def count_answer(m, text):
    """清點類問題：模擬主程式查 InstrumentLedger 的回答"""
    hits = m.match_instruments(m.normalize_text(text))
    names = [s.yolo for _, _, s in hits if s.yolo] or list(FAKE_LEDGER)
    out = []
    for n in names:
        row = FAKE_LEDGER.get(n)
        if not row:
            continue
        zh = m.INST_ZH.get(n, n)
        outside = {p: k for p, k in row.items() if p in ("surgeon", "neutral") and k}
        if outside:
            out.append(zh + "：" + "、".join(f"{PLACE_ZH[p]}{k}把" for p, k in outside.items()))
    return ("還沒收回的：" + "；".join(out)) if out else "都收回了"


def _kind(m, rag, text):
    """和主程式同一套判斷（v5 有 classify_voice 就直接用；v4 用這裡的簡化版）"""
    if hasattr(m, "classify_voice"):
        m.RAG_USE_LLM = rag.use_llm           # --no-llm 時不聊天
        return m.classify_voice(text)
    cmd = m.parse_command(text)
    if cmd.kind in SAFE_FIRST:
        return cmd
    qk = question_kind(text)
    if qk:
        return m.Command("count_q" if qk == "count" else "question", text=text)
    return cmd


def route(m, rag, text, on_sentence=None):
    """回傳 (類別, 要唸的話, 細節, 是否已經用 on_sentence 一句句唸過)"""
    cmd = _kind(m, rag, text)
    if cmd.kind in SAFE_FIRST:
        return "口令", cmd.describe(), "（安全指令優先，不當問句）", False
    if cmd.kind == "count_q":
        return "清點問題", count_answer(m, text), "（主程式會查 InstrumentLedger 即時資料；這裡用模擬數量）", False
    if cmd.kind in ("question", "chat"):
        t0 = time.time()
        a = rag.answer(text, on_sentence=on_sentence)
        src = "、".join(f"{t}({s})" for _, t, s in a.sources) or "—"
        detail = f"模式 {a.mode}｜第一句 {a.first_ms} ms｜全部 {(time.time() - t0) * 1000:.0f} ms｜參考：{src}"
        if a.note:
            detail += f"\n          {a.note}"
        kind = "聊天→LLM" if (a.mode == "chat" or cmd.kind == "chat") else "問句→RAG"
        return kind, a.text, detail, on_sentence is not None
    if cmd.kind in ("none", "ambiguous"):
        return "聽不懂", "沒有這個口令", cmd.reason, False
    return "口令", cmd.describe(), "（手臂照原本流程動作）", False


def run_voice(m, handle):
    """語音版：借用主程式的 VoiceWorker（麥克風一直開著、Breeze-ASR 辨識、自動判斷中英文）"""
    done = threading.Event()
    box = {}

    def on_result(res):
        box["res"] = res
        done.set()

    vw = m.VoiceWorker(post=lambda f, *args: f(*args), on_result=on_result,
                       log=lambda msg, tag=None: print(f"  [語音] {msg}"))
    vw.start()
    print("語音模型載入中（第一次約 10～30 秒）…")
    while vw.status not in ("ready", "fail"):
        time.sleep(0.2)
    if vw.status == "fail":
        print(f"語音無法使用：{vw.status_msg}")
        return
    print(f"{vw.status_msg}\n按一下 Enter（不要按住）開始說話，說完再按一下 Enter（輸入 q 再按 Enter 離開）；比較直觀的是 GUI 版：python rag_gui.py")
    while True:
        try:
            if input("\n[Enter] 開始說話 > ").strip().lower() == "q":
                break
            done.clear()
            vw.start_recording()
            input("  🎙 收音中…說完按 Enter ")
            vw.stop_recording(m.REC_TAIL_SEC)
        except (EOFError, KeyboardInterrupt):
            break
        if not done.wait(30):
            print("  辨識逾時")
            continue
        res = box["res"]
        if not res.get("ok"):
            print(f"  聽不清楚：{res.get('reason', '')}")
            continue
        conf = res.get("conf") or 0.0
        print(f"你說> {res['text']}（信心 {conf * 100:.0f}%）")
        if conf < m.VOICE_CONF_MIN:
            print(f"  信心低於門檻 {m.VOICE_CONF_MIN * 100:.0f}% → 主程式會請醫師再說一次")
        handle(res["text"])
    vw.stop()


def main():
    ap = argparse.ArgumentParser(description="RAG 語音問答外部模擬")
    default_main = next((os.path.join(HERE, f) for f in ("VoicePlam_Gear_v5.py", "VoicePlam_Gear_v4.py")
                         if os.path.exists(os.path.join(HERE, f))), "VoicePlam_Gear_v4.py")
    ap.add_argument("--main", default=default_main)
    ap.add_argument("--voice", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--speak", action="store_true")
    a = ap.parse_args()

    print(f"載入主程式口令解析：{os.path.basename(a.main)} …")
    m = load_main(a.main)
    rag = SurgicalRAG(use_llm=not a.no_llm)
    if not a.no_llm:
        import surgical_rag
        surgical_rag.warmup()                       # 背景先把 LLM 載入顯示卡
    print(f"SOP：{len(rag.chunks)} 段（{rag.sop_dir}）｜LLM：{'關閉' if a.no_llm else 'Ollama（沒開會自動改抽取式）'}")
    speaker = m.Speaker(log=lambda *x: None) if (a.speak or a.voice) else None

    def handle(text, echo=False):
        lang = "en" if text_is_english(text) else "zh"
        t0 = time.time()
        if echo:
            print(f"\n你說> {text}")

        def on_sentence(sent):                      # LLM 每產生一句就先印出來／唸出來
            print(f"  🔊 +{time.time() - t0:.1f}s  {sent}")
            if speaker:
                speaker.say(sent, lang)

        kind, say, detail, streamed = route(m, rag, text, on_sentence)
        print(f"  判斷：{kind}\n  回覆：{say}\n  細節：{detail}")
        if speaker and kind != "口令" and not streamed:
            speaker.say(say, lang)

    if a.voice:
        run_voice(m, handle)
        return
    if a.demo:
        for t in DEMO:
            handle(t, echo=True)
        if speaker:
            time.sleep(3)
        return
    print("輸入一句話按 Enter（空白行或 Ctrl+C 離開）")
    while True:
        try:
            t = input("\n你說> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not t:
            break
        handle(t)


if __name__ == "__main__":
    main()
