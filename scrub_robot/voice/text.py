
"""文字正規化、簡轉繁、語言判斷。"""
import re

from scrub_robot.config import *

# Whisper 中文常輸出簡體字（缝合、镊子、准备手术）→ 比對前轉成繁體。只列口令裡用到、簡繁不同的字，不需要額外套件
S2T = str.maketrans("个准号备对开换术笔缝记这针钳镊麦", "個準號備對開換術筆縫記這針鉗鑷麥")
_OPENCC = None


def to_traditional(text):
    """
    整句轉成台灣繁體（畫面顯示、紀錄都用繁體）：
      有裝 OpenCC（pip install opencc-python-reimplemented）→ s2twp 整句轉換，連用詞一起轉成台灣用法
      沒裝 → 只用上面的 S2T 表轉口令會用到的字（比對口令不受影響，但其他字可能還是簡體）
    """
    global _OPENCC
    if not text:
        return text
    if _OPENCC is None:
        _OPENCC = False
        try:
            from opencc import OpenCC
            for cfg in ("s2twp", "s2twp.json"):        # opencc-python-reimplemented 用 s2twp；官方 opencc 套件用 s2twp.json
                try:
                    _OPENCC = OpenCC(cfg)
                    break
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            pass
    if _OPENCC:
        try:
            return _OPENCC.convert(text)
        except Exception:  # noqa: BLE001
            pass
    return text.translate(S2T)


def traditional_engine():
    to_traditional("测")
    return "OpenCC（台灣繁體）" if _OPENCC else "內建簡繁表（只含口令用字；完整轉換請 pip install opencc-python-reimplemented）"


def normalize_text(text):
    """
    比對前的統一格式（中英文都適用）：
      小寫；彎引號 ’ → '；句讀（，。,.!?、；：）一律變成「,」（保留停頓，用來分辨「No, scissors」與「No scissors」）；
      其他符號（連字號 needle-nose、括號、引號）→ 空白；多個空白合併
    """
    t = (text or "").lower().replace("’", "'").replace("‘", "'").translate(S2T)
    t = re.sub(r"\s*[，。,.!?！？、；;：:…]+\s*", ",", t)
    t = re.sub(r"[^\w',]+", " ", t)
    t = re.sub(r" +", " ", t)
    return t.strip(" ,")


_CJK_RE = re.compile(r"[㐀-鿿豈-﫿]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def text_lang(text):
    """
    辨識出來的文字是中文還是英文 → "zh" / "en" / None（沒有文字）
    有任何中文字 → 中文（「我要 scissors」是用中文在講）；只有英文字母 → 英文
    比 Whisper 的語言偵測可靠：Breeze 中英混用模型對英文也常判「中文 99%」，
    但它會把英文直接寫成英文字母（scissors），看文字就知道說的是哪種語言
    """
    if _CJK_RE.search(text or ""):
        return "zh"
    if _LATIN_RE.search(text or ""):
        return "en"
    return None


def _is_ascii_word(w):
    return bool(w) and all(ord(c) < 128 for c in w)


def has_word(norm, w):
    """
    norm 中有沒有 w。中文：一般子字串；英文：前後不能接英文字母
    （避免 no ⊂ nose、not ⊂ note、stop ⊂ nonstop 這類誤判）
    """
    w = normalize_text(w)
    if not _is_ascii_word(w):
        return w in norm
    return re.search(r"(?<![a-z'])" + re.escape(w) + r"(?![a-z])", norm) is not None


def has_any(norm, words):
    return any(has_word(norm, w) for w in words)
