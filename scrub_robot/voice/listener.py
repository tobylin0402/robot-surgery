
"""麥克風收音與 Whisper 辨識。"""
import math
import os
import queue
import sys
import threading
import time

import numpy as np

from scrub_robot import config
from scrub_robot.config import *
from scrub_robot.gpu import *
from scrub_robot.voice.text import *
from scrub_robot.voice.commands import *

def pip_hint(pkgs):
    """給出「用目前這個 Python」安裝的指令，避免裝到別的環境"""
    return f'"{sys.executable}" -m pip install {pkgs}'


def import_error_text(name, err, pkgs):
    msg = str(err)
    if "aifc" in msg or "audioop" in msg:          # Python 3.13 移除了這兩個標準模組，舊版 SpeechRecognition 會匯入失敗
        return (f"{name} 版本太舊，不支援 Python {sys.version_info.major}.{sys.version_info.minor}（{msg}）"
                f"→ 執行：{pip_hint('-U SpeechRecognition standard-aifc audioop-lts')}")
    return f"{name} 匯入失敗（{msg}）→ 執行：{pip_hint(pkgs)}"


def open_microphone(sr):
    """開啟麥克風：先試 16 kHz，不支援就用裝置預設取樣率 → (src, mic, 錯誤)"""
    last_err = None
    for rate in (16000, None):
        try:
            kw = {"device_index": MIC_DEVICE_INDEX}
            if rate:
                kw["sample_rate"] = rate
            mic = sr.Microphone(**kw)
            return mic.__enter__(), mic, None
        except AttributeError as e:          # SpeechRecognition 找不到 PyAudio 時會丟 AttributeError
            return None, None, f"找不到 PyAudio → Ubuntu 先 sudo apt install portaudio19-dev，再 {pip_hint('pyaudio')}"
        except Exception as e:  # noqa: BLE001
            last_err = e
    return None, None, last_err


def describe_mic(sr, index):
    try:
        names = sr.Microphone.list_microphone_names()
        if index is not None and 0 <= index < len(names):
            return f"#{index} {names[index]}"
    except Exception:  # noqa: BLE001
        pass
    return "系統預設麥克風"


def run_mic_test():
    """python handover_flow_gui.py --mic-test：列出麥克風 → 錄 3 秒 → 顯示音量 → 用 Whisper 辨識"""
    print("== 1. 套件 ==")
    print(f"  目前 Python：{sys.executable}（{sys.version.split()[0]}）")
    try:
        import speech_recognition as sr
        print("  SpeechRecognition OK")
    except Exception as e:  # noqa: BLE001
        print("  [失敗] " + import_error_text("SpeechRecognition", e, "SpeechRecognition"))
        return False
    try:
        import pyaudio  # noqa: F401
        print("  PyAudio OK")
    except Exception as e:  # noqa: BLE001
        print(f"  [失敗] PyAudio 匯入失敗（{e}）→ Ubuntu 先 sudo apt install portaudio19-dev，再 {pip_hint('pyaudio')}")
        return False
    print("== 2. 麥克風清單（填入 MIC_DEVICE_INDEX 可指定）==")
    try:
        for i, n in enumerate(sr.Microphone.list_microphone_names()):
            print(f"  [{i}] {n}")
    except Exception as e:  # noqa: BLE001
        print(f"  無法列出：{e}")
    print(f"  目前使用：{describe_mic(sr, MIC_DEVICE_INDEX)}")
    src, mic, err = open_microphone(sr)
    if src is None:
        print(f"  [失敗] 麥克風無法開啟：{err}")
        return False
    print("== 3. 錄音 3 秒，請說「剪刀」==")
    frames, t0 = [], time.time()
    while time.time() - t0 < 3.0:
        frames.append(src.stream.read(src.CHUNK))
    mic.__exit__(None, None, None)
    raw = b"".join(frames)
    pcm = sr.AudioData(raw, src.SAMPLE_RATE, src.SAMPLE_WIDTH).get_raw_data(convert_rate=16000, convert_width=2)
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.abs(x).max()) if x.size else 0.0
    rms_db = 20 * math.log10(float(np.sqrt(np.mean(x * x))) + 1e-12)
    print(f"  整體音量 {rms_db:.1f} dBFS（門檻 {REC_MIN_DBFS}）、峰值 {peak:.3f}")
    if peak < 0.01:
        print("  [失敗] 幾乎沒有聲音：檢查系統設定的輸入裝置／麥克風是否靜音，或改 MIC_DEVICE_INDEX")
    print("== 4. Whisper 辨識 ==")
    logs = []
    vw = VoiceWorker(post=lambda f, *a: f(*a), on_result=lambda r: None, log=lambda m, t=None: logs.append(m))
    vw.model = vw._load_whisper()
    for m in logs:
        print("  " + m)
    if vw.model is None:
        print(f"  [失敗] {vw.status_msg}")
        return False
    vw.rate, vw.width = src.SAMPLE_RATE, src.SAMPLE_WIDTH
    res = vw._recognize(raw, sr)
    print(f"  {vw.device_desc}｜語言：{LANG_NAME.get(res.get('lang'), '—')}｜結果：{res}")
    if res.get("ok"):
        print(f"  口令解析：{parse_command(res['text']).describe()}")
    return True


def find_breeze_dir():
    """在 BREEZE_DIR 底下找含 model.bin 的資料夾：先找指定的版本（int8_float16 等），找不到再找任何一個"""
    if not os.path.isdir(config.BREEZE_DIR):
        return None
    hits = [dp for dp, _, fn in os.walk(config.BREEZE_DIR) if "model.bin" in fn and ".cache" not in dp]
    for dp in hits:
        if os.path.basename(dp) == BREEZE_VARIANT:
            return dp
    return hits[0] if hits else None


class VoiceWorker(threading.Thread):
    """
    麥克風一直開著讀取（避免每次開關裝置的延遲），只有「收音中」才把音訊放進緩衝。
    放開腳踏後再收 REC_TAIL_SEC 秒才封口，交給另一條執行緒做 Whisper，收音不會被辨識卡住。
    失敗（沒裝 faster-whisper / 沒有麥克風）→ status = "fail"，GUI 用紅字顯示原因，不提供手動輸入。
    """

    def __init__(self, post, on_result, log=print):
        super().__init__(daemon=True)
        self.post, self.on_result, self.log = post, on_result, log
        self.running = True
        self.status = "loading"
        self.status_msg = "語音模型載入中…"
        self.lock = threading.Lock()
        self._rec = False
        self._buf = []
        self._t0 = 0.0
        self._skip_until = 0.0
        self._stop_at = None
        self.jobs = queue.Queue()
        self.model = None
        self.mic_ok = False
        self.level_dbfs = -120.0          # 即時麥克風音量（給 GUI 音量條，確認麥克風真的有收到聲音）
        self.mic_name = ""
        self.device_desc = "Whisper：未載入"
        self.rate, self.width = 16000, 2
        self.cur_lang = START_LANG if VOICE_LANGUAGE == "auto" else VOICE_LANGUAGE
        self.breeze_path = None

    def ready(self):
        return self.status == "ready"

    def start_recording(self, skip_sec=0.0):
        with self.lock:
            now = time.time()
            self._buf, self._rec, self._stop_at = [], True, None
            self._t0, self._skip_until = now, now + skip_sec

    def stop_recording(self, tail):
        with self.lock:
            if self._rec and self._stop_at is None:
                self._stop_at = time.time() + tail

    def stop(self):
        self.running = False
        self.jobs.put(None)

    def _to_mock(self, why):
        """語音無法使用（保留函式名稱，內容改為「失敗」狀態）"""
        self.status = "mock"
        self.status = "fail"
        self.status_msg = f"語音無法使用：{why}"
        self.log(f"語音無法使用：{why}", "err")

    def _load_whisper(self):
        try:
            from faster_whisper import WhisperModel
        except Exception as e:  # noqa: BLE001
            self._to_mock(import_error_text("faster-whisper", e, "faster-whisper"))
            return None
        # 自動選擇：有 GPU 先試 GPU，任何一步失敗（缺 cuBLAS/cuDNN、顯卡太舊等）就退回下一個方案，最後才用 CPU
        breeze = WHISPER_MODEL == "breeze"
        gpu_plans = ([("cuda", "int8_float16"), ("cuda", "float16")] if breeze and BREEZE_VARIANT != "float16"
                     else [("cuda", "float16")])
        if breeze:
            path = self._prepare_breeze()
            if path is None:
                return None
        if COMPUTE_DEVICE == "cpu":
            plans = [("cpu", "int8")]
        elif COMPUTE_DEVICE == "cuda" or ct2_cuda_count() > 0:
            plans = gpu_plans + [("cpu", "int8")]
            loaded, missing = preload_cuda_libs_for_whisper()
            if missing:
                hint = pip_hint('nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"')
                self.log("Whisper GPU 缺少函式庫：" + "、".join(missing[:3]) + " → " + hint, "warn")
            elif loaded:
                self.log(f"已載入 Whisper GPU 函式庫：{'、'.join(loaded)}", "info")
        else:
            plans = [("cpu", "int8")]
        last_err = None
        for device, compute in plans:
            try:
                model = self._load_model(WhisperModel, device, compute)
                # 先用 0.5 秒靜音試跑一次：GPU 函式庫缺少時，錯誤常常到第一次辨識才出現
                segs, _ = model.transcribe(np.zeros(8000, dtype=np.float32), language="zh", beam_size=1)
                list(segs)
                name = "Breeze-ASR-25" if breeze else f"Whisper {WHISPER_MODEL}"
                self.device_desc = f"{name}：{device.upper()}（{compute}）"
                trad = f"另外簡轉繁（{traditional_engine()}）" if TRADITIONAL_CONVERT else "模型直接輸出"
                self.log(f"語音模型 {name}，使用 {device.upper()}（{compute}）｜文字：{trad}", "ok")
                if breeze and device == "cpu":
                    self.log("Breeze 模型很大，用 CPU 每句可能要等好幾秒；請確認 GPU 驅動與 CUDA 函式庫", "warn")
                return model
            except Exception as e:  # noqa: BLE001
                last_err = e
                if device == "cuda":
                    self.log(f"語音模型用 GPU（{compute}）失敗，改試下一個方案：{e}", "warn")
        self._to_mock(f"Whisper 載入失敗：{last_err}")
        return None

    def _prepare_breeze(self):
        """找本機的 Breeze 模型；沒有就從 Hugging Face 下載（約 1.5 GB，只需一次）→ 回傳模型資料夾，失敗回傳 None"""
        path = find_breeze_dir()
        if path:
            self.breeze_path = path
            return path
        manual = (f'hf download {BREEZE_REPO} --include "{BREEZE_VARIANT}/*" --local-dir '
                  f'"{config.BREEZE_DIR}"')
        try:
            from huggingface_hub import snapshot_download
        except Exception:  # noqa: BLE001
            self._to_mock(f"找不到 Breeze 模型，也無法自動下載（缺 huggingface_hub）→ {pip_hint('huggingface_hub')}，"
                          f"或手動執行：{manual}")
            return None
        self.status_msg = f"下載 Breeze-ASR-25（{BREEZE_VARIANT}，約 1.5 GB，只需一次）…"
        self.log(f"本機沒有 Breeze 模型，開始下載到 {config.BREEZE_DIR}（只需一次）", "info")
        try:
            snapshot_download(BREEZE_REPO, allow_patterns=[f"{BREEZE_VARIANT}/*"], local_dir=config.BREEZE_DIR)
        except Exception as e:  # noqa: BLE001
            self._to_mock(f"Breeze 模型下載失敗（{e}）→ 確認網路，或手動執行：{manual}")
            return None
        path = find_breeze_dir()
        if path is None:
            self._to_mock(f"下載完成但找不到 model.bin（{config.BREEZE_DIR}）→ 請手動執行：{manual}")
            return None
        self.breeze_path = path
        return path

    def _load_model(self, WhisperModel, device, compute):
        if WHISPER_MODEL == "breeze":
            self.status_msg = f"載入 Breeze-ASR-25（{device.upper()}）中…"
            return WhisperModel(self.breeze_path, device=device, compute_type=compute)
        self.status_msg = f"載入 Whisper「{WHISPER_MODEL}」（{device.upper()}）中…"
        try:
            return WhisperModel(WHISPER_MODEL, device=device, compute_type=compute, local_files_only=True)
        except Exception:  # noqa: BLE001
            self.status_msg = f"本機沒有 Whisper「{WHISPER_MODEL}」，下載中（只需一次）…"
            return WhisperModel(WHISPER_MODEL, device=device, compute_type=compute)

    def run(self):
        try:
            import speech_recognition as sr
        except Exception as e:  # noqa: BLE001
            self._to_mock(import_error_text("SpeechRecognition", e, "SpeechRecognition"))
            return
        src, mic, err = open_microphone(sr)
        if src is None:
            self._to_mock(f"麥克風無法開啟：{err}")
            return
        self.mic_ok = True
        self.mic_name = describe_mic(sr, MIC_DEVICE_INDEX)
        self.rate, self.width, chunk = src.SAMPLE_RATE, src.SAMPLE_WIDTH, src.CHUNK
        self.log(f"麥克風已開啟：{self.mic_name}（{self.rate} Hz）", "ok")

        def load():                        # Whisper 在背景載入，載入期間麥克風音量條照常更新
            self.model = self._load_whisper()
            if self.model is not None:
                threading.Thread(target=self._transcribe_loop, args=(sr,), daemon=True).start()
                self.status = "ready"
                self.status_msg = f"麥克風待命：{self.mic_name}｜{self.device_desc}｜{self.rate} Hz"
        threading.Thread(target=load, daemon=True).start()
        try:
            while self.running:
                data = src.stream.read(chunk)
                now = time.time()
                x = np.frombuffer(data, dtype=np.int16 if self.width == 2 else np.int32).astype(np.float32)
                x /= 32768.0 if self.width == 2 else 2147483648.0
                lv = 20.0 * math.log10(float(np.sqrt(np.mean(x * x))) + 1e-9) if x.size else -120.0
                self.level_dbfs = max(lv, self.level_dbfs - 3.0)     # 峰值保持、緩慢下降，比較好讀
                with self.lock:
                    if self._rec and now >= self._skip_until:
                        self._buf.append(data)
                    if self._rec and self._stop_at is None and now - self._t0 > REC_MAX_SEC:
                        self._stop_at = now
                        self.log("超過最長收音時間，自動結束收音", "warn")
                    if self._rec and self._stop_at is not None and now >= self._stop_at:
                        self.jobs.put(b"".join(self._buf))
                        self._buf, self._rec, self._stop_at = [], False, None
        except Exception as e:  # noqa: BLE001
            if self.running:
                self._to_mock(f"麥克風讀取失敗：{e}")
        finally:
            self.mic_ok = False
            try:
                mic.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass

    def _transcribe_loop(self, sr):
        while self.running:
            raw = self.jobs.get()
            if raw is None:
                break
            try:
                res = self._recognize(raw, sr)
            except Exception as e:  # noqa: BLE001
                res = dict(ok=False, text="", conf=0.0, reason=f"辨識例外：{e}")
            self.post(self.on_result, res)

    def _recognize(self, raw, sr):
        dur = len(raw) / float(self.rate * self.width)
        if dur < REC_MIN_SEC:
            return dict(ok=False, text="", conf=0.0, reason=f"收音太短（{dur:.2f} 秒）", dur=dur)
        pcm = sr.AudioData(raw, self.rate, self.width).get_raw_data(convert_rate=16000, convert_width=2)
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        dbfs = 20.0 * math.log10(rms + 1e-12)
        if dbfs < REC_MIN_DBFS:
            return dict(ok=False, text="", conf=0.0, reason=f"音量太小（{dbfs:.0f} dBFS）", dbfs=dbfs, dur=dur)
        return self._recognize_x(x, dbfs, dur)

    def _recognize_x(self, x, dbfs, dur):
        """16 kHz 音訊 → 辨識結果。回覆語言（lang）依「辨識出來的文字」決定，見 text_lang()"""
        lang, p_zh = self._pick_lang(x)
        text, conf = self._transcribe_lang(x, lang)
        # 語言判錯的補救：短口令（尤其台灣口音說 scissors）常被判成中文，用中文辨識就變成怪字 → 聽不出口令
        # → 換另一種語言再辨識一次，哪一種能解析出口令就用哪一種
        if VOICE_LANGUAGE == "auto" and LANG_RETRY and needs_lang_retry(text):
            alt = "en" if lang == "zh" else "zh"
            t2, c2 = self._transcribe_lang(x, alt)
            if t2 and classify_voice(t2).kind not in ("none", "chat"):
                self.log(f"用{LANG_NAME[lang]}聽不出口令（「{text}」），改用{LANG_NAME[alt]}：「{t2}」", "info")
                lang, text, conf = alt, t2, c2
        if not text:
            # 沒有文字就無法判斷語言 → 不帶 lang，「請再說一次」用上一句的語言
            # （Breeze 的語言偵測幾乎都說「中文 99%」，連英文也是，不能拿來決定回覆語言）
            return dict(ok=False, text="", conf=0.0, reason="沒有辨識到語音", dbfs=dbfs, dur=dur)
        if VOICE_LANGUAGE == "auto":
            lang = text_lang(text) or self.cur_lang     # 回覆語言 = 辨識出來的文字是中文還是英文
        self.cur_lang = lang
        return dict(ok=True, text=text, conf=conf, dbfs=dbfs, dur=dur, lang=lang, p_zh=p_zh)

    def _transcribe_lang(self, x, lang):
        """用指定語言辨識 → (文字, 信心)；兩種語言的提示詞都列出全部器械與口令，提高短口令的辨識率"""
        if lang == "en":
            prompt = ("Surgical commands: " + ", ".join(s.en for s in INSTRUMENTS)
                      + ". Start case. Cancel. No, I want the forceps. I don't want the scissors. Take back the instrument. Closing.")
        else:
            prompt = "手術室口令：準備手術、" + "、".join(s.zh for s in INSTRUMENTS) + "、取消、不是，要、拿走器械、縫合。"
        segments, _ = self.model.transcribe(
            x, language=lang, beam_size=WHISPER_BEAM_SIZE,
            initial_prompt=prompt, vad_filter=True, vad_parameters=WHISPER_VAD_PARAMS,
            condition_on_previous_text=False)
        texts, logprobs = [], []
        for seg in segments:
            if seg.no_speech_prob > WHISPER_NO_SPEECH_MAX:
                continue
            texts.append(seg.text)
            logprobs.append(seg.avg_logprob)
        text = "".join(texts).strip()
        if lang == "zh" and TRADITIONAL_CONVERT:
            text = to_traditional(text)              # 保險用：原版 Whisper 常輸出簡體（口令比對另外內建簡繁對照，不受影響）
        if not text:
            return "", 0.0
        return text, math.exp(sum(logprobs) / len(logprobs))      # 平均 log 機率 → 幾何平均機率

    def _pick_lang(self, x):
        """
        判斷這句話是中文還是英文 → (語言, 中文所佔比例)
        只取 Whisper 對 zh、en 的機率重新正規化：p_zh' = p_zh / (p_zh + p_en)
        |p_zh' - p_en'| < LANG_SWITCH_MARGIN → 判斷不清，維持目前語言（遲滯，避免來回跳）
        transcribe 回傳的 info 在讀取片段前就算好了，不讀片段 → 只多跑一次語言偵測
        """
        if VOICE_LANGUAGE != "auto":
            return VOICE_LANGUAGE, None
        try:
            _, info = self.model.transcribe(x, language=None, beam_size=1, vad_filter=True,
                                            vad_parameters=WHISPER_VAD_PARAMS)
            probs = dict(getattr(info, "all_language_probs", None) or [])
            if not probs:
                probs = {info.language: info.language_probability}
        except Exception as e:  # noqa: BLE001
            self.log(f"語言判斷失敗，沿用{LANG_NAME[self.cur_lang]}：{e}", "warn")
            return self.cur_lang, None
        pz = probs.get("zh", 0.0) + probs.get("yue", 0.0)     # 粵語也算中文
        pe = probs.get("en", 0.0)
        tot = pz + pe
        if tot < 1e-6:
            return self.cur_lang, None
        pz /= tot
        new = "zh" if pz >= 0.5 else "en"
        if new != self.cur_lang and abs(2 * pz - 1) < LANG_SWITCH_MARGIN:
            return self.cur_lang, pz
        return new, pz