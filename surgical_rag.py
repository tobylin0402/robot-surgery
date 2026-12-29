# -*- coding: utf-8 -*-
"""
surgical_rag.py：手術室語音問答（RAG）— 只回答問題，不控制手臂
==================================================================
流程：問句 → 在 sop/*.md 找最相關的幾段（BM25，不用載入任何模型）
      → 交給本機 Ollama 小型 LLM 用一兩句話回答
      → Ollama 沒開、逾時或沒裝 → 直接唸最相關那段的前一兩句（系統不會卡住）

只用 Python 內建套件＋numpy（主程式本來就有），HTTP 用 urllib，不必另裝 requests。

選配（要 LLM 整理答案才需要）：
    1. 安裝 Ollama：https://ollama.com
    2. ollama pull qwen3:1.7b
沒裝也能用：會改用「抽取式回答」（直接唸 SOP 原文）。

SOP 資料：sop/ 資料夾裡的 Markdown，每個「# 標題」一段，標題寫清楚（標題也會被檢索）。

v2（降低延遲＋一般聊天）：
  * 串流：Ollama 一邊產生一邊回傳，每湊滿一句（。！？）就呼叫 on_sentence(句子)，
    呼叫端可以馬上丟給 TTS 唸，不用等整段寫完。Answer.first_ms＝第一句出來花了幾毫秒。
  * 聊天：SOP 查不到（或主程式判斷不是口令）時，交給 Ollama 當一般助理聊天（mode="chat"），
    不再回「資料中沒有」。本機模型沒有連網，問天氣／新聞會老實說不知道。
"""
import json
import math
import threading
import time
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- 設定（可用環境變數覆蓋）----------------
SOP_DIR = os.getenv("RAG_SOP_DIR", os.path.join(HERE, "sop"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "qwen3:1.7b")
LLM_TIMEOUT = float(os.getenv("RAG_LLM_TIMEOUT", "60"))   # 秒；超過就改用抽取式回答
                                                         # （第一次要把模型載入顯示卡，可能要 10～30 秒；啟動時會先預熱）
LLM_KEEP_ALIVE = os.getenv("RAG_LLM_KEEP_ALIVE", "10m")    # 閒置後自動卸載，讓出記憶體
LLM_CHAT = os.getenv("RAG_CHAT", "1") != "0"   # SOP 查不到時改成一般聊天（0＝關掉，回 NO_INFO）
CHAT_HISTORY = 3     # 聊天時記住最近幾輪對話，讓「那明天呢？」這種接話也聽得懂
TOP_K = 3
CHUNK_CHARS = 220
MIN_SCORE = 6.0      # 最相關段落的 BM25 原始分數低於這個值 → 視為資料裡沒有，回答「資料中沒有」
                     # （範例 SOP 實測：相關問題 11～39 分；「今天天氣如何」只有 2.5 分）

NO_INFO = {"zh": "資料中沒有這項資訊，請詢問刷手護理師。",
           "en": "That isn't in my notes. Please ask the scrub nurse."}

# ---------------- 問句判斷 ----------------
# 只看「明確的疑問詞」：單一個「嗎」不算，因為「可以給我剪刀嗎」還是叫器械
QUESTION_WORDS_ZH = ("什麼", "甚麼", "怎麼", "怎樣", "如何", "為什麼", "為何", "哪個", "哪一", "哪裡", "哪邊",
                     "多少", "幾把", "幾支", "幾個", "是不是", "有沒有", "能不能", "可不可以",
                     "下一步", "步驟", "流程", "注意什麼", "要注意")
QUESTION_WORDS_EN = ("what", "how", "why", "where", "which", "when", "should i", "can you tell",
                     "next step", "is it", "are there", "do i", "does it")
# 清點類問題：答案是「現在的數量」→ 主程式查 InstrumentLedger，不經 LLM
COUNT_WORDS = ("缺", "少了", "還沒回", "沒回來", "回來了", "都回來", "還在外面", "幾把", "幾支", "清點結果",
               "missing", "how many", "all back", "count")
# 有這些詞代表在問「做法」而不是「現在的數字」，例「清點不符怎麼辦」→ RAG
PROCEDURE_WORDS = ("怎麼辦", "如何", "為什麼", "為何", "原則", "規定", "流程", "步驟", "怎麼做", "what should", "how do")


def _norm(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _has(t, words):
    for w in words:
        if w.isascii():
            if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t):
                return True
        elif w in t:
            return True
    return False


def question_kind(text):
    """回傳 None（不是問句）/ "count"（清點狀態問題）/ "sop"（做法問題 → RAG）"""
    t = _norm(text)
    if not t:
        return None
    # 不用「結尾是問號」判斷：Whisper 常在「可以給我剪刀嗎」後面自動加「？」，那還是叫器械
    is_q = _has(t, QUESTION_WORDS_ZH) or _has(t, QUESTION_WORDS_EN)
    is_count = _has(t, COUNT_WORDS) and not _has(t, PROCEDURE_WORDS)
    # 清點詞本身就代表在問狀態（「剪刀都回來了嗎」不能被當成叫剪刀）→ 不需要疑問詞
    if is_count:
        return "count"
    return "sop" if is_q else None


# 英文問句 → 補上中文關鍵詞再檢索（SOP 是中文，BM25 沒辦法跨語言比對）
EN2ZH = {
    "scissors": "剪刀", "pliers": "尖嘴鉗", "marker": "麥克筆", "needle holder": "持針器", "needle": "針",
    "scalpel": "手術刀", "hemostat": "止血鉗", "forceps": "鑷", "suture": "縫線 縫合", "sharp": "銳器",
    "take back": "拿走器械", "take it": "拿走器械", "cancel": "取消", "count": "清點", "wrong": "不符",
    "mismatch": "不符", "missing": "缺 不符", "neutral": "中立區", "used": "已使用區", "hand": "手",
    "palm": "手心", "release": "鬆手", "let go": "鬆手", "pedal": "踏板", "grip": "握住", "hand over": "遞交",
    "next": "下一步", "closing": "縫合", "close": "縫合", "lost": "看不到手 離開畫面",
}


def expand_query(text):
    t = _norm(text)
    extra = [zh for en, zh in EN2ZH.items() if _has(t, (en,))]
    return text + " " + " ".join(extra) if extra else text


def text_is_english(text):
    letters = re.findall(r"[A-Za-z]", text or "")
    cjk = re.findall(r"[一-鿿]", text or "")
    return len(letters) > 2 * len(cjk)


# ---------------- 切塊 ----------------
@dataclass
class Chunk:
    source: str
    title: str
    text: str


def load_chunks(sop_dir=SOP_DIR, max_chars=CHUNK_CHARS):
    """以 Markdown「#」標題為單位切塊；太長再依句號切。標題併入每塊，提升檢索命中"""
    chunks = []
    if not os.path.isdir(sop_dir):
        return chunks
    for name in sorted(os.listdir(sop_dir)):
        if not name.endswith(".md"):
            continue
        title, buf = os.path.splitext(name)[0], []

        def flush():
            body = "".join(buf).strip()
            buf.clear()
            for piece in _split(body, max_chars) if body else []:
                chunks.append(Chunk(name, title, piece))

        with open(os.path.join(sop_dir, name), encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    flush()
                    title = line.lstrip("#").strip()
                else:
                    buf.append(line.strip() + "\n")
        flush()
    return chunks


def _split(text, max_chars):
    if len(text) <= max_chars:
        return [text]
    out, cur = [], ""
    for s in re.split(r"(?<=[。！？\n])", text):
        if len(cur) + len(s) > max_chars and cur:
            out.append(cur.strip())
            cur = ""
        cur += s
    if cur.strip():
        out.append(cur.strip())
    return out


# ---------------- BM25（中文用字元二元組＋單字；英文用單字）----------------
_PUNCT = re.compile(r"[\s，。、！？!?,.；;：:「」()（）\-#*]")


def _tokens(text):
    t = text.lower()
    words = re.findall(r"[a-z]+", t)
    cjk = _PUNCT.sub("", re.sub(r"[a-z0-9]+", "", t))
    return words + [cjk[i:i + 2] for i in range(len(cjk) - 1)] + list(cjk)


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(_tokens(d)) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q = _tokens(query)
        res = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            res[i] = s
        return res


# ---------------- Ollama ----------------
SYSTEM_PROMPT = {
    "zh": ("你是手術室刷手機器人的語音助理。只能根據【參考資料】回答，用繁體中文，"
           "一到兩句話，口語、簡短，適合直接唸出來。資料裡沒有的就說「資料中沒有這項資訊，請詢問刷手護理師」，"
           "不要自己編。你不能控制機器手臂，有人要器械時請他直接說器械名稱。"),
    "en": ("You are the voice assistant of a scrub-nurse robot in an operating room. Answer ONLY from the "
           "[Reference] notes (they are in Chinese), in English, one or two short spoken sentences. If the notes "
           "do not contain the answer, say \"That isn't in my notes. Please ask the scrub nurse.\" "
           "You cannot move the arm; to get an instrument, the surgeon should just say its name."),
}


CHAT_PROMPT = {
    "zh": ("你是手術室刷手機器人的語音助理，個性友善、簡潔。用繁體中文口語回答，一到兩句話，"
           "不要用條列、表情符號或 Markdown，因為會直接被唸出來。"
           "你沒有連網，不知道現在的天氣、新聞、時間或股價，被問到就老實說查不到即時資訊，不要編造。"
           "不提供醫療診斷或用藥建議，這類問題請對方詢問主治醫師。"
           "你不能直接控制機器手臂；要器械時請醫師直接說器械名稱，例如「剪刀」。"),
    "en": ("You are the friendly, concise voice assistant of a scrub-nurse robot in an operating room. "
           "Reply in spoken English, one or two short sentences, no lists, emoji or Markdown (it is read aloud). "
           "You have no internet access, so you do not know the current weather, news or time: say so honestly, "
           "never make it up. Do not give medical diagnoses or drug advice. You cannot move the arm directly; "
           "to get an instrument the surgeon should just say its name, e.g. \"scissors\"."),
}

# 句子結尾：中文標點直接切；英文句點後面要接空白/換行才切（避免 3.5 被切開）
_SENT_END = re.compile(r"([。！？!?；;\n]|\.(?=\s))")
_FIRST_COMMA = re.compile(r"[，,]")
FIRST_PIECE_MIN = 8   # 第一句還沒結束、但已經有逗號且超過這麼多字 → 先唸前半句，再降一點延遲


def _clean_for_tts(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[*#`_>]+", "", text)                       # Markdown 符號
    text = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", "", text)  # 表情符號
    return text.strip()


class _SentenceStream:
    """把一段段串流進來的文字湊成句子，每湊滿一句就丟給 on_sentence"""

    def __init__(self, on_sentence):
        self.on_sentence, self.buf, self.sent, self.first_t = on_sentence, "", [], None
        self.in_think = False

    def feed(self, piece):
        self.buf += piece
        # qwen3 若仍吐出 <think>…</think>，整段丟掉
        if "<think>" in self.buf:
            if "</think>" not in self.buf:
                return
            self.buf = re.sub(r"<think>.*?</think>", "", self.buf, flags=re.S)
        while True:
            m = _SENT_END.search(self.buf)
            if not m and not self.sent:
                c = _FIRST_COMMA.search(self.buf)
                if c and c.start() >= FIRST_PIECE_MIN:
                    m = c
            if not m:
                return
            self._emit(self.buf[:m.end()])
            self.buf = self.buf[m.end():]

    def _emit(self, s):
        s = _clean_for_tts(s)
        if not s or not re.search(r"[\w一-鿿]", s):
            return
        if self.first_t is None:
            self.first_t = time.time()
        self.sent.append(s)
        if self.on_sentence:
            self.on_sentence(s)

    def close(self):
        self._emit(self.buf)
        self.buf = ""
        return "".join(x + " " if x[-1:].isascii() else x for x in self.sent).strip()


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))   # Ollama 在本機，不走系統代理


def ollama_stream(messages, on_sentence=None, num_predict=120, temperature=0.2):
    """串流呼叫 Ollama /api/chat。回傳 (完整文字, 第一句出現的時間 epoch 秒或 None)"""
    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": True,
        "think": False,                       # qwen3 關掉思考模式，延遲低很多
        "keep_alive": LLM_KEEP_ALIVE,
        "options": {"temperature": temperature, "num_ctx": 2048, "num_predict": num_predict},
    }
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    ss = _SentenceStream(on_sentence)
    with _opener().open(req, timeout=LLM_TIMEOUT) as r:
        for line in r:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line.decode("utf-8"))
            if obj.get("error"):
                raise ValueError(obj["error"])
            ss.feed(obj.get("message", {}).get("content", ""))
            if obj.get("done"):
                break
    return ss.close(), ss.first_t


def sop_messages(question, contexts, lang="zh"):
    ctx = "\n\n".join(f"[{i + 1}]（{c.title}）{c.text}" for i, c in enumerate(contexts))
    return [{"role": "system", "content": SYSTEM_PROMPT[lang]},
            {"role": "user", "content": f"【參考資料 / Reference】\n{ctx}\n\n【問題 / Question】{question}"}]


def ollama_chat(question, contexts, lang="zh"):
    """（相容舊版）一次拿到完整答案"""
    return ollama_stream(sop_messages(question, contexts, lang))[0]


def warmup(log=print):
    """背景預熱：先叫 Ollama 把模型載入顯示卡，第一次真的問問題時就不會等很久。Ollama 沒開就安靜結束"""
    def job():
        body = {"model": LLM_MODEL, "prompt": "", "keep_alive": LLM_KEEP_ALIVE}
        req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            t0 = __import__("time").time()
            _opener().open(req, timeout=120).read()
            log(f"[RAG] Ollama 模型 {LLM_MODEL} 已載入（{__import__('time').time() - t0:.1f} 秒）")
        except Exception as e:  # noqa: BLE001
            log(f"[RAG] Ollama 預熱失敗（問問題時會改唸 SOP 原文）：{e}")

    threading.Thread(target=job, daemon=True).start()


def _extractive(text, max_chars=80):
    out = ""
    for s in re.split(r"(?<=[。！？])", text.replace("\n", "")):
        if len(out) + len(s) > max_chars and out:
            break
        out += s
    out = re.sub(r"（範例資料[^）]*）", "", out)
    return out or text[:max_chars]


# ---------------- 主類別 ----------------
@dataclass
class Answer:
    text: str            # 要唸出來的話（完整）
    mode: str            # "llm"（依 SOP）/ "chat"（一般聊天）/ "extractive" / "no_info"
    sources: list        # [(檔名, 標題, 分數)]
    note: str = ""       # 例如 LLM 失敗原因
    first_ms: int = 0    # 從開始到第一句可以唸的毫秒數（串流的體感延遲）
    total_ms: int = 0    # 整段答案完成的毫秒數


class SurgicalRAG:
    def __init__(self, sop_dir=SOP_DIR, use_llm=True, log=print, chat=LLM_CHAT):
        self.sop_dir, self.use_llm, self.log, self.chat = sop_dir, use_llm, log, chat
        self.history = []            # 聊天記錄 [(問, 答)]，只給聊天模式用
        self._lock = threading.Lock()
        self.reload()

    def reload(self):
        """SOP 改了之後呼叫，重新切塊、建索引（BM25 很快，幾十段不到 0.1 秒）"""
        self.chunks = load_chunks(self.sop_dir)
        self.bm25 = BM25([f"{c.title} {c.title} {c.text}" for c in self.chunks]) if self.chunks else None

    def retrieve(self, query, k=TOP_K):
        if not self.bm25:
            return []
        s = self.bm25.scores(expand_query(query))
        order = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in order if s[i] >= MIN_SCORE]

    def _chat_messages(self, question, lang):
        msgs = [{"role": "system", "content": CHAT_PROMPT[lang]}]
        for q, a in self.history[-CHAT_HISTORY:]:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return msgs + [{"role": "user", "content": question}]

    def answer(self, question, lang=None, on_sentence=None, allow_chat=True):
        """回答一句話。on_sentence(句子)：串流時每產生一句就呼叫一次（可直接丟給 TTS）。
        SOP 有相關段落 → 依 SOP 回答；沒有 → 一般聊天（allow_chat 且 self.chat）；LLM 不能用 → 抽取式 / NO_INFO。
        不論哪種模式，on_sentence 至少會被呼叫一次。"""
        t0 = time.time()
        lang = lang or ("en" if text_is_english(question) else "zh")
        hits = self.retrieve(question)
        srcs = [(c.source, c.title, round(s, 2)) for c, s in hits]
        ctx = [c for c, _ in hits]
        chat = not hits and allow_chat and self.chat
        note, spoken = "", []

        def emit(sent):
            spoken.append(sent)
            if on_sentence:
                on_sentence(sent)

        def done(text, mode, first=None, n=None):
            n = note if n is None else n
            ms = lambda t: int(((t or time.time()) - t0) * 1000)  # noqa: E731
            if not spoken:
                emit(text)
            return Answer(text, mode, srcs, n, ms(first), ms(None))

        if self.use_llm and (hits or chat):
            msgs = sop_messages(question, ctx, lang) if hits else self._chat_messages(question, lang)
            try:
                with self._lock:   # 一次只問一題，避免兩題的句子交錯唸
                    text, first = ollama_stream(msgs, emit, num_predict=120 if hits else 90,
                                                temperature=0.2 if hits else 0.6)
                if text:
                    if chat:
                        self.history = (self.history + [(question, text)])[-CHAT_HISTORY:]
                    return done(text, "llm" if hits else "chat", first)
                note = "LLM 回傳空白"
            except (urllib.error.URLError, OSError, TimeoutError, KeyError, ValueError) as e:
                note = f"LLM 無法使用：{e}"
            if spoken:   # 唸到一半斷線：已經唸出去的就當答案
                return done(" ".join(spoken), "llm" if hits else "chat", None, note + "（只收到部分回答）")
        if not hits:
            return done(NO_INFO[lang], "no_info", None, note)
        return done(_extractive(ctx[0].text), "extractive", None, note)
