
"""提示音與語音播報（TTS）。"""
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import deque

import numpy as np

from scrub_robot.config import *
from scrub_robot.common import *

class SoundFX:
    """Windows 用 winsound.Beep；Linux/macOS 產生 wav 交給 aplay/paplay/afplay；都沒有就用終端機響鈴"""
    PATTERNS = {"up": [(880, 80), (1320, 110)],
                "down": [(1320, 80), (880, 110)],
                "error": [(440, 130), (0, 70), (440, 130)]}

    def __init__(self, log=print):
        self.log = log
        self.q = queue.Queue()
        self.player = None
        if not sys.platform.startswith("win"):
            for p in ("aplay", "paplay", "afplay"):
                if shutil.which(p):
                    self.player = p
                    break
        self.cache = {}
        threading.Thread(target=self._worker, daemon=True).start()

    def ding_up(self):
        self.q.put("up")

    def ding_down(self):
        self.q.put("down")

    def error(self):
        self.q.put("error")

    def stop(self):
        self.q.put(None)

    def _worker(self):
        while True:
            name = self.q.get()
            if name is None:
                break
            try:
                self._play(name)
            except Exception as e:  # noqa: BLE001
                self.log(f"提示音播放失敗：{e}", "warn")

    def _play(self, name):
        pat = self.PATTERNS[name]
        if sys.platform.startswith("win"):
            import winsound
            for f, ms in pat:
                if f > 0:
                    winsound.Beep(f, ms)
                else:
                    time.sleep(ms / 1000)
            return
        if self.player:
            path = self.cache.get(name) or self._make_wav(name, pat)
            subprocess.run([self.player, path], timeout=3,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        sys.stdout.write("\a")
        sys.stdout.flush()
        time.sleep(sum(ms for _, ms in pat) / 1000)

    def _make_wav(self, name, pat, sr=16000):
        chunks = []
        for f, ms in pat:
            n = int(sr * ms / 1000)
            t = np.arange(n) / sr
            if f > 0:
                fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.005)   # 前後 5 ms 淡入淡出，避免爆音
                chunks.append(0.4 * np.sin(2 * np.pi * f * t) * fade)
            else:
                chunks.append(np.zeros(n))
        data = (np.concatenate(chunks) * 32767).astype(np.int16)
        path = os.path.join(tempfile.gettempdir(), f"handover_{name}.wav")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(data.tobytes())
        self.cache[name] = path
        return path


def _mp3_player():
    """找可以播 mp3 的程式（edge-tts 輸出 mp3）"""
    for cmd in (["mpg123", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"],
                ["mpv", "--no-video", "--really-quiet"], ["cvlc", "--play-and-exit", "--quiet"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


class Speaker:
    """
    背景執行緒依序播報。引擎順序（TTS_ENGINE = "auto"）：
      edge-tts（台灣國語神經網路語音，有快取）→ espeak-ng → spd-say → pyttsx3 / PowerShell
    edge-tts 的每一句都存成 tts_cache/<雜湊>.mp3：同一句話只要產生一次，之後不連網也能播。
    程式啟動時會在背景先把固定台詞全部產生好，第一次講話就不會延遲。

    兩級優先（v5.2）：流程提示（請鬆手、看不到手、已取消…）一定排在聊天／SOP 回答前面
      正在唸聊天時來了提示 → 立刻切斷聊天 → 唸提示 → 從被切斷的那一句重新唸完聊天
      說「取消」「停止」→ drop_chat()：剩下的聊天不再唸
      踩住腳踏說話（v5.3）→ hold_chat()：聊天暫停；流程提示照樣會唸
      只影響「唸出來的順序」，不碰 LLM 的產生過程與對話記憶（那些在 surgical_rag.py）
      例外：pyttsx3 無法中途切斷，會等正在唸的那一句唸完
    """
    VOICE_KEYS_ZH = ("zh-tw", "zh_tw", "zh-cn", "chinese", "hanhan", "yating", "zhiwei", "huihui", "cmn", "mandarin")

    def __init__(self, log=print):
        self.log = log
        self.rate_pct = rate_pct(EDGE_RATE)        # 播報語速（百分比），所有語音引擎共用
        self.busy = False
        self.engine = "未播報過"
        self.lang = "zh"
        self._warned = False
        self._edge_down_until = 0.0
        self._lock = threading.Lock()
        self.player = _mp3_player()
        try:
            import edge_tts  # noqa: F401
            self.edge_ok = True
        except ImportError:
            self.edge_ok = False
        if TTS_ENGINE in ("auto", "edge") and not (self.edge_ok and self.player):
            miss = [x for x, ok in (("pip install edge-tts", self.edge_ok),
                                    ("sudo apt install mpg123", self.player)) if not ok]
            self.log("想要更自然的台灣國語播報：" + "、".join(miss) + "（目前先用 espeak-ng）", "info")
        self._q = queue.PriorityQueue()            # (級別, 序號, 文字, 語言, 聊天編號)；級別 0 = 流程提示、1 = 聊天
        self._plock = threading.Lock()             # 保護下面四個變數
        self._seq = 0
        self._chat_id = 0                          # drop_chat() 會加 1，舊編號的聊天句子就作廢
        self._chat_now = False                     # 現在唸的這句是不是聊天
        self._cut = threading.Event()              # 有提示要插隊 → 切斷正在唸的聊天
        self._worker_thread = None
        self._hold_until = 0.0                     # 這個時間之前不唸聊天（踩腳踏說話時）
        threading.Thread(target=self._worker, daemon=True).start()
        if TTS_KEEP_CACHE and self.edge_ok and self.player and TTS_ENGINE in ("auto", "edge"):
            threading.Thread(target=self._prewarm, daemon=True).start()

    def say(self, text, lang="zh", chat=None):
        """chat=None：流程提示，插到所有聊天前面；chat=chat_token()：聊天／SOP 回答，可以被提示切斷"""
        with self._plock:
            self._seq += 1
            self._q.put((0 if chat is None else 1, self._seq, text, lang, chat))
            if chat is None and self._chat_now:
                self._cut.set()

    def chat_token(self):
        """開始回答一題時取得編號，這一題的每一句都帶著它"""
        with self._plock:
            return self._chat_id

    def chat_alive(self, token):
        with self._plock:
            return token == self._chat_id

    def drop_chat(self):
        """剩下的聊天不再唸（醫師說取消／停止）→ 回傳原本有沒有聊天在唸或在排隊"""
        with self._plock:
            had = self._chat_now or any(it[0] == 1 for it in list(self._q.queue))
            self._chat_id += 1
            if self._chat_now:
                self._cut.set()
            return had

    def set_rate(self, pct):
        """改語速：下一句開始生效（正在播的那句不會中斷）"""
        self.rate_pct = max(-50, min(50, int(pct)))

    def clear(self):
        """清掉還沒播的句子（連按語音測試時，不要一句接一句排很久）"""
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    def hold_chat(self):
        """聊天先暫停：正在唸的那句馬上切斷，恢復後從那一句重新唸。流程提示不受影響"""
        with self._plock:
            self._hold_until = time.time() + CHAT_HOLD_MAX_SEC
            if self._chat_now:
                self._cut.set()

    def resume_chat(self, delay=0.0):
        """聊天可以繼續了（delay：再等幾秒，用在點踩之後，看是不是要踩第二下）"""
        with self._plock:
            self._hold_until = time.time() + delay

    def _wait_hold(self):
        """暫停中而且沒有流程提示要唸 → 在這裡等"""
        while True:
            with self._plock:
                top = self._q.queue[0][0] if self._q.queue else 1
                if time.time() >= self._hold_until or top < 1:
                    return
            time.sleep(0.02)

    def stop(self):
        with self._plock:
            self._seq += 1
            self._q.put((-1, self._seq, None, None, None))

    # ---------------- 可以中途切斷的播放 ----------------
    def _play_cmd(self, cmd, timeout=20):
        """執行外部播放程式；聊天被插隊時立刻停掉 → (returncode, stderr)，被切斷時 returncode = None"""
        if self._cut.is_set():
            return None, b""
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t_end = time.time() + timeout
        while True:
            try:
                _, err = proc.communicate(timeout=0.03)
                return proc.returncode, err or b""
            except subprocess.TimeoutExpired:
                if self._cut.is_set() or time.time() > t_end:
                    cut = self._cut.is_set()
                    proc.kill()
                    proc.communicate()
                    return (None if cut else -1), b""

    # ---------------- 引擎順序 ----------------
    def _engines(self):
        edge = [("edge-tts", self._edge)]
        if sys.platform.startswith("win"):
            rest = [("pyttsx3", self._pyttsx3), ("PowerShell", self._powershell)]
        elif sys.platform.startswith("linux"):
            rest = [("espeak-ng", self._espeak), ("spd-say", self._spd_say), ("pyttsx3", self._pyttsx3)]
        else:
            rest = [("pyttsx3", self._pyttsx3)]
        if TTS_ENGINE == "edge" or TTS_ENGINE == "auto":
            return edge + rest
        if TTS_ENGINE == "espeak":
            return [("espeak-ng", self._espeak), ("spd-say", self._spd_say), ("pyttsx3", self._pyttsx3)]
        if TTS_ENGINE == "pyttsx3":
            return [("pyttsx3", self._pyttsx3)] + [e for e in rest if e[0] != "pyttsx3"]
        return rest

    def _worker(self):
        if sys.platform.startswith("win"):
            try:                              # pyttsx3 (SAPI5) 在子執行緒中需先初始化 COM
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:  # noqa: BLE001
                try:
                    import comtypes
                    comtypes.CoInitialize()
                except Exception:  # noqa: BLE001
                    pass
        self._worker_thread = threading.current_thread()
        while True:
            self._wait_hold()
            item = self._q.get()
            level, _, text, lang, chat = item
            if text is None:
                break
            with self._plock:
                if level == 1:
                    if chat != self._chat_id:                       # 已經被取消的聊天 → 丟掉
                        continue
                    if time.time() < self._hold_until or (self._q.queue and self._q.queue[0][0] == 0):
                        # 剛好踩下腳踏，或剛好有提示進來 → 聊天放回去，等一下再唸
                        self._q.put(item)
                        continue
                self._cut.clear()
                self._chat_now = level == 1
            self.lang = lang
            self.busy = True
            used = None
            for name, fn in self._engines():
                if fn(text):
                    used = name
                    break
                if self._cut.is_set():                              # 被切斷，不是引擎壞掉 → 不要換引擎重唸
                    break
            with self._plock:
                cut = self._chat_now and self._cut.is_set() and used is None
                self._chat_now = False
                self._cut.clear()
                if cut and chat == self._chat_id:
                    self._q.put(item)                               # 序號不變 → 提示唸完後，從這一句接著唸
            if cut:
                self.busy = False
                continue
            if used is None:
                self.engine = "無（沒有聲音）"
                print(f"[語音播報（無 TTS 引擎）] {text}")
                if not self._warned:
                    self._warned = True
                    hint = ("sudo apt install espeak-ng speech-dispatcher" if sys.platform.startswith("linux")
                            else "pip install pyttsx3")
                    self.log(f"機器人沒有語音：找不到可用的語音引擎 → 請執行 {hint}", "err")
            elif used != self.engine:
                self.engine = used
                self.log(f"語音播報引擎：{used}", "ok")
            self.busy = False

    # ---------------- edge-tts（快取 + 背景預先產生）----------------
    @staticmethod
    def _edge_voice(lang):
        return EDGE_VOICE_EN if lang == "en" else EDGE_VOICE

    def _cache_path(self, text, voice):
        import hashlib
        key = f"{voice}|{rate_str(self.rate_pct)}|{EDGE_PITCH}|{EDGE_VOLUME}|{text}"   # 不同語速各存一份
        return os.path.join(TTS_CACHE_DIR, hashlib.md5(key.encode("utf-8")).hexdigest() + ".mp3")

    def _edge_make(self, text, path, voice):
        """產生 mp3（需要網路）；先寫暫存檔再改名，避免播到寫一半的檔案"""
        if time.time() < self._edge_down_until:
            return False
        import asyncio
        import edge_tts
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{threading.get_ident()}.tmp"
        try:
            kw = dict(rate=rate_str(self.rate_pct), pitch=EDGE_PITCH, volume=EDGE_VOLUME)
            try:                                  # 新版 edge-tts 有內建重試參數；舊版沒有就用預設
                comm = edge_tts.Communicate(text, voice, max_retries=4, retry_delay=2.0, **kw)
            except TypeError:
                comm = edge_tts.Communicate(text, voice, **kw)
            on_worker = threading.current_thread() is self._worker_thread   # 背景預先產生的不受插隊影響

            async def save():
                task = asyncio.ensure_future(comm.save(tmp))
                t_end = time.time() + 20
                while not task.done():
                    await asyncio.wait({task}, timeout=0.05)
                    cut = on_worker and self._cut.is_set()
                    if not task.done() and (cut or time.time() > t_end):
                        task.cancel()
                        await asyncio.wait({task}, timeout=1.0)
                        if cut:
                            return False
                        raise TimeoutError("產生語音逾時")
                task.result()                     # 有例外就在這裡丟出來
                return True
            if not asyncio.run(save()):           # 聊天還在產生語音就被插隊：不是網路問題，不停用 edge
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return False
            if os.path.getsize(tmp) < 500:
                raise RuntimeError("產生的音檔是空的")
            os.replace(tmp, path)
            return True
        except Exception as e:  # noqa: BLE001
            self._edge_down_until = time.time() + 60          # 連不上就 60 秒內不再嘗試，直接用備援
            self.log(f"edge-tts 產生語音失敗（可能沒網路），暫時改用備援引擎：{e}", "warn")
            try:
                os.remove(tmp)
            except OSError:
                pass
            return False

    def _edge(self, text):
        if not (self.edge_ok and self.player):
            return False
        voice = self._edge_voice(self.lang)
        if not TTS_KEEP_CACHE:                    # 不留檔：產生到系統暫存區 → 播放 → 立刻刪除
            import tempfile
            fd, path = tempfile.mkstemp(suffix=".mp3", prefix="handover_tts_")
            os.close(fd)
            try:
                if not self._edge_make(text, path, voice):
                    return False
                return self._play_cmd(self.player + [path])[0] == 0
            except Exception:  # noqa: BLE001
                return False
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        path = self._cache_path(text, voice)
        if not os.path.exists(path):
            with self._lock:
                if not os.path.exists(path) and not self._edge_make(text, path, voice):
                    return False
        try:
            return self._play_cmd(self.player + [path])[0] == 0
        except Exception:  # noqa: BLE001
            return False

    def _prewarm(self):
        """把所有固定台詞先產生好（含每個器械名稱），之後播放不用等網路"""
        texts = set()
        for lang, table in SAY_BY_LANG.items():
            voice = self._edge_voice(lang)
            for tpl in table.values():
                keys = set(re.findall(r"\{(\w+)\}", tpl))
                if len(keys) > 1 or "items" in keys:   # 兩個名稱的組合、清點清單 → 用到時才產生
                    continue
                if keys:
                    k = keys.pop()
                    texts.update((tpl.format(**{k: sp.en if lang == "en" else sp.zh}), voice) for sp in INSTRUMENTS)
                else:
                    texts.add((tpl, voice))
        made = 0
        for t, voice in sorted(texts):
            path = self._cache_path(t, voice)
            if os.path.exists(path):
                continue
            with self._lock:
                if not os.path.exists(path):
                    if not self._edge_make(t, path, voice):
                        return
                    made += 1
            time.sleep(EDGE_PREWARM_GAP_SEC)      # 放慢預先產生的速度，避免被服務端當成大量請求而擋掉
        if made:
            self.log(f"edge-tts 已預先產生 {made} 句台詞（{EDGE_VOICE}／{EDGE_VOICE_EN}，語速 {rate_str(self.rate_pct)}）", "ok")

    # ---------------- 其他引擎 ----------------
    def _pyttsx3(self, text):
        try:
            import pyttsx3
        except ImportError:
            return False
        try:
            engine = pyttsx3.init()
            keys = ("en-us", "en_us", "english", "zira", "david") if self.lang == "en" else self.VOICE_KEYS_ZH
            for v in engine.getProperty("voices"):
                tag = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
                if any(k in tag for k in keys):
                    engine.setProperty("voice", v.id)
                    break
            engine.setProperty("rate", int(180 * (1 + self.rate_pct / 100)))   # pyttsx3：每分鐘字數
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            return True
        except Exception as e:  # noqa: BLE001
            self.log(f"pyttsx3 播報失敗：{e}", "warn")
            return False

    def _powershell(self, text):
        if not sys.platform.startswith("win"):
            return False
        import base64
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        ps = ("Add-Type -AssemblyName System.Speech;"
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
              "try { $s.SelectVoiceByHints('NotSet','NotSet',0,[System.Globalization.CultureInfo]'" + ("en-US" if self.lang == "en" else "zh-TW") + "') } catch {};"
              f"$s.Rate = {max(-10, min(10, round(self.rate_pct / 10)))};"   # SAPI 語速 -10 ~ 10
              f"$t = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}'));"
              "$s.Speak($t)")
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return True
        except Exception:  # noqa: BLE001
            return False

    def _espeak(self, text):
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            return False
        voices = (ESPEAK_VOICE_EN, "en-us", "en") if self.lang == "en" else (ESPEAK_VOICE, "cmn", "zh")  # 新版叫 cmn，舊版叫 zh
        for voice in voices:
            try:
                rc, err = self._play_cmd([exe, "-v", voice, "-s", str(int(ESPEAK_SPEED * (1 + self.rate_pct / 100))),
                                          "-p", str(ESPEAK_PITCH), text])
                if rc is None:
                    return False
                if rc == 0 and b"not found" not in err.lower():
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def _spd_say(self, text):
        exe = shutil.which("spd-say")
        if not exe:
            return False
        try:
            rc, _ = self._play_cmd([exe, "-w", "-r", str(self.rate_pct), "-l", "en" if self.lang == "en" else "zh", text])
            if rc is None:                        # spd-say 只是送出請求，真正在唸的是 speech-dispatcher → 要另外叫它停
                subprocess.run([exe, "-C"], timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return rc == 0
        except Exception:  # noqa: BLE001
            return False


class ChatPause:
    """
    踩腳踏 ↔ 聊天暫停（v5.3）。暫停：一踩下去；恢復：要同時滿足
      (1) 腳已經放開  (2) 錄到的話都辨識、處理完了
    點踩（強制鬆手的第一下）放開後多等一下再恢復，免得踩第二下時聊天又斷一次
    """

    def __init__(self, speaker):
        self.speaker = speaker
        self.down = False
        self.pending = 0                   # 已開始收音、還沒拿到辨識結果的句數

    def press(self):
        self.down = True
        self.speaker.hold_chat()

    def rec_start(self):
        self.pending += 1

    def release(self):
        self.down = False
        if self.pending == 0:
            self.speaker.resume_chat(delay=PEDAL_DOUBLE_GAP_SEC + 0.1)

    def result(self):
        self.pending = max(0, self.pending - 1)
        if self.pending == 0 and not self.down:
            self.speaker.resume_chat()