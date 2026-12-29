
"""口令解析。"""
import re
from dataclasses import dataclass

from scrub_robot import config
from scrub_robot.config import *
from scrub_robot.voice import surgical_rag
from scrub_robot.voice.text import *
from scrub_robot.voice.text import _is_ascii_word

RAG_OK, RAG_ERR = True, ""

@dataclass
class Command:
    kind: str                       # redirect / cancel / take_back / instrument / ambiguous / none
    spec: object = None
    text: str = ""
    reason: str = ""

    def describe(self):
        if self.kind == "instrument":
            return f"器械：{self.spec.zh}"
        if self.kind == "redirect":
            return f"取消並改拿：{self.spec.zh}"
        if self.kind == "cancel" and self.spec is not None:
            return f"取消：不要{self.spec.zh}"
        return {"cancel": "取消", "take_back": "拿走器械", "prep": "準備手術（建立清點基準）",
                "close": "縫合（清點）", "question": "問句（查 SOP 回答，不動手臂）",
                "count_q": "清點問題（查清點紀錄，不動手臂）",
                "chat": "一般對話（交給 AI 聊天，不動手臂）"}.get(self.kind, f"無效（{self.reason}）")


def _keyword_table():
    table = []
    for s in INSTRUMENTS:
        for kw in s.keywords:
            table.append((normalize_text(kw), s))
    for kw, key in USER_ALIASES.items():
        if key in SPEC_BY_KEY:
            table.append((normalize_text(kw), SPEC_BY_KEY[key]))
    return table


def match_instruments(norm):
    """找出文字中所有器械關鍵字 → [(start, end, spec)]；被更長關鍵字包住的短關鍵字會被移除"""
    hits = []
    for kw, spec in _keyword_table():
        if not kw:
            continue
        i = norm.find(kw)
        while i >= 0:
            # 英文關鍵字前面不能接字母（clip applier 不算 plier）；後面可以接（複數 markers、forcepses 也算）
            if not (_is_ascii_word(kw) and i > 0 and "a" <= norm[i - 1] <= "z"):
                hits.append((i, i + len(kw), spec))
            i = norm.find(kw, i + 1)
    keep = [m for m in hits
            if not any(o[0] <= m[0] and m[1] <= o[1] and (o[1] - o[0]) > (m[1] - m[0]) for o in hits)]
    return sorted(keep, key=lambda m: m[0])


def parse_command(text):
    norm = normalize_text(text)
    if not norm:
        return Command("none", text=text, reason="沒有文字")
    hits = match_instruments(norm)
    specs = []
    for _, _, s in hits:
        if s not in specs:
            specs.append(s)
    if len(specs) >= 3:                               # Whisper 把提示詞整串吐出來的幻覺
        return Command("none", text=text, reason="出現太多器械，疑似辨識幻覺")
    if has_any(norm, PREP_WORDS):
        return Command("prep", text=text)
    if has_any(norm, CLOSE_WORDS):
        return Command("close", text=text)
    if has_any(norm, NEG_WORDS) and specs:
        # 「不要剪刀」「I don't want the scissors」「no scissors」：否定詞直接接在唯一的器械前面 → 拒絕它 = 取消
        # （原本會被當成「改拿剪刀」，英文的 don't want 更會直接去拿剪刀）
        if len(specs) == 1 and not has_any(norm, SWITCH_WORDS) and REJECT_NOUN_RE.search(norm[:hits[0][0]]):
            return Command("cancel", spec=specs[0], text=text, reason=f"不要{specs[0].zh}")   # spec = 指定要取消的器械
        last = max(hits, key=lambda m: m[0])[2]       # 「不是，要 XX」「No, I want XX」→ 取最後提到的器械
        return Command("redirect", spec=last, text=text)
    if has_any(norm, CANCEL_WORDS):
        return Command("cancel", text=text)
    if has_any(norm, TAKE_BACK_WORDS):
        return Command("take_back", text=text)
    if len(specs) == 1:
        return Command("instrument", spec=specs[0], text=text)
    if len(specs) > 1:
        return Command("ambiguous", text=text, reason="同時聽到多種器械")
    return Command("none", text=text, reason="沒有對應的口令")


def classify_voice(text):
    """
    v5：口令解析 + 問句判斷。順序：
      準備手術／縫合／取消（含「不要 XX」）→ 照原本口令（安全方向優先）
      問句 → question（做法，查 SOP）/ count_q（清點狀態）→ 都不動手臂
      其他 → 照原本口令（叫器械、改拿、拿走…）
    """
    cmd = parse_command(text)
    if not (RAG_ENABLED and RAG_OK) or cmd.kind in SAFE_BEFORE_QUESTION:
        return cmd
    qk = surgical_rag.question_kind(text)
    if qk == "count":
        return Command("count_q", text=text)
    if qk == "sop":
        return Command("question", text=text)
    if cmd.kind == "none" and cmd.reason == "沒有對應的口令" and chat_allowed(text):
        return Command("chat", text=text)
    return cmd


def chat_allowed(text):
    if not (config.RAG_CHAT and RAG_USE_LLM):
        return False
    t = normalize_text(text)
    if len(re.sub(r"[\s\W_]", "", t)) < CHAT_MIN_CHARS:
        return False
    return not any(w in t for w in CHAT_IGNORE)


def needs_lang_retry(text):
    """自動判斷語言時，這句要不要換另一種語言重聽一次"""
    k = classify_voice(text).kind
    if k == "none":
        return True
    # 聊天句：短句才重聽（「Scissors」被判成中文會變成兩三個怪字），長句就是在聊天，不浪費時間
    return k == "chat" and len(re.sub(r"\s", "", text)) <= LANG_RETRY_CHAT_MAX
