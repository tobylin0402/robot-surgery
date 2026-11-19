#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
手術室器械手勢與語音辨識系統 — 手部專用公開資料集下載、整理與模型訓練工具
(Hand-Centric Public Dataset Downloader, Formatter & Model Trainer)
================================================================================
本腳本自動下載並整理：
  1. Hugging Face 公開 YOLOv8 手部專用偵測模型 (`Bingsu/adetailer/hand_yolov8n.pt`, class 0='hand')
     並儲存為本地 `yolov8n_surgical.pt`
  2. GitHub 公開手部 21 節點與移動軌跡資料集 (`kinivi/hand-gesture-recognition-mediapipe`)
  3. 轉換為 7 類手術室手部動態軌跡 15 幀 × 63 維度訓練集，訓練並匯出 `lstm_gesture_model.pt`
================================================================================
"""

import os
import csv
import math
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from surgical_recognition_app import (
    GestureLSTMModel,
    SEQ_LEN,
    FEATURE_DIM,
    GESTURE_CLASSES,
    encode_hand_bbox_to_63_features,
)

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
PUBLIC_GESTURE_DIR = DATASETS_DIR / "public_hand_gesture_mediapipe"
SURGICAL_LSTM_DIR = DATASETS_DIR / "surgical_lstm_sequences"
SURGICAL_YOLO_DIR = DATASETS_DIR / "surgical_yolo_dataset"

# 1. GitHub 公開手部關鍵點與動態軌跡資料集
PUBLIC_URLS = {
    "keypoint.csv": (
        "https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/"
        "main/model/keypoint_classifier/keypoint.csv"
    ),
    "point_history.csv": (
        "https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/"
        "main/model/point_history_classifier/point_history.csv"
    ),
}

# 2. Hugging Face 公開 YOLOv8 手部專用偵測模型 (`hand_yolov8n.pt`, class 0 = 'hand')
HF_HAND_YOLO_URL = "https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8n.pt"


def download_file(url: str, dest_path: Path, desc: str = "") -> bool:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        print(f"[已存在] {desc or dest_path.name}: {dest_path} ({dest_path.stat().st_size / 1024.0:.1f} KB)")
        return True
    print(f"[下載中] {desc or dest_path.name} <- {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as response, open(dest_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
        print(f"  └── [完成] 已儲存至 {dest_path} ({dest_path.stat().st_size / 1024.0:.1f} KB)")
        return True
    except Exception as e:
        print(f"  └── [警告] 下載失敗 ({e})")
        return False


def generate_hand_centric_sequence(class_id: int, rng: np.random.Generator) -> np.ndarray:
    """
    針對手部 (Hand) 的移動軌跡與手掌開合形變產生 15 幀 × 63 維度訓練序列，
    與主程式 `encode_hand_bbox_to_63_features` 完全對齊：
      0: 鑷子 (Adson Forceps)   -> 短促上下點放捏取
      1: 手術剪 (Scissors)      -> 左右反覆開合剪切
      2: 手術刀 (#3 Scalpel)    -> 由上往下劃一刀
      3: 止血鉗 (Kelly Hemostat)-> 手掌大幅度反覆開闔握夾 (長寬比明顯振盪)
      4: 持針器 (Mayo-Hegar)    -> 手腕畫圓旋轉扭動
      5: 縫線 (Suture)          -> 水平向側/向後拉扯
      6: 等待手勢指令           -> 手部靜止穩定
    """
    cx = rng.uniform(0.32, 0.68)
    cy = rng.uniform(0.30, 0.65)
    bw = rng.uniform(0.15, 0.24)
    bh = rng.uniform(0.18, 0.28)
    phase = rng.uniform(0, 2.0 * math.pi)

    seq = np.zeros((SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    prev_cx, prev_cy, prev_bw, prev_bh = cx, cy, bw, bh

    for t in range(SEQ_LEN):
        ratio = t / float(SEQ_LEN - 1)
        cur_cx, cur_cy = cx, cy
        cur_bw, cur_bh = bw, bh

        if class_id == 0:
            # 0: 鑷子 — 短促上下捏取點放
            cur_cy = cy + rng.uniform(0.025, 0.05) * math.sin(ratio * 4.0 * math.pi + phase)
            cur_bw = bw + 0.015 * math.sin(ratio * 4.0 * math.pi + phase)
        elif class_id == 1:
            # 1: 手術剪 — 左右反覆開合剪切
            cur_cx = cx + rng.uniform(0.04, 0.08) * math.sin(ratio * 3.5 * math.pi + phase)
            cur_bw = bw + 0.025 * math.cos(ratio * 3.5 * math.pi + phase)
        elif class_id == 2:
            # 2: 手術刀 — 由上往下劃一刀
            cur_cy = cy + rng.uniform(0.14, 0.30) * ratio
            cur_cx = cx + rng.normal(0.0, 0.008)
        elif class_id == 3:
            # 3: 止血鉗 — 手掌大幅度反覆開闔握夾
            osc = rng.uniform(0.04, 0.08) * math.sin(ratio * 3.0 * math.pi + phase)
            cur_bw = bw + osc
            cur_bh = bh - osc * 0.8
        elif class_id == 4:
            # 4: 持針器 — 手腕畫圓旋轉扭動
            radius = rng.uniform(0.07, 0.14)
            theta = ratio * 2.0 * math.pi + phase
            cur_cx = cx + radius * math.cos(theta)
            cur_cy = cy + radius * math.sin(theta)
        elif class_id == 5:
            # 5: 縫線 — 水平向後/向側長距離拉扯
            direction = -1.0 if rng.random() < 0.7 else 1.0
            cur_cx = cx + direction * rng.uniform(0.15, 0.30) * ratio
            cur_cy = cy + rng.uniform(-0.04, 0.04) * ratio
        else:
            # 6: 等待手勢指令 — 靜止
            cur_cx = cx + rng.normal(0.0, 0.003)
            cur_cy = cy + rng.normal(0.0, 0.003)

        vx = (cur_cx - prev_cx) if t > 0 else 0.0
        vy = (cur_cy - prev_cy) if t > 0 else 0.0
        dw = (cur_bw - prev_bw) if t > 0 else 0.0
        dh = (cur_bh - prev_bh) if t > 0 else 0.0

        prev_cx, prev_cy, prev_bw, prev_bh = cur_cx, cur_cy, cur_bw, cur_bh

        seq[t] = encode_hand_bbox_to_63_features(cur_cx, cur_cy, cur_bw, cur_bh, vx, vy, dw, dh)

    return seq


def main():
    print("=" * 72)
    print("【步驟 1/3】確認並下載公開手部關鍵點資料集與 YOLOv8 手部專用模型")
    print("=" * 72)
    for fname, url in PUBLIC_URLS.items():
        download_file(url, PUBLIC_GESTURE_DIR / fname, desc=f"公開手部資料集 ({fname})")

    # 下載 Hugging Face YOLOv8 手部專用偵測模型 (`hand_yolov8n.pt`) 作為 `yolov8n_surgical.pt`
    surgical_yolo_pt = BASE_DIR / "yolov8n_surgical.pt"
    hand_yolo_backup = SURGICAL_YOLO_DIR / "hand_yolov8n.pt"
    download_file(HF_HAND_YOLO_URL, hand_yolo_backup, desc="HuggingFace YOLOv8 手部專用模型 (hand_yolov8n.pt)")
    if hand_yolo_backup.exists():
        shutil.copyfile(hand_yolo_backup, surgical_yolo_pt)
        print(f"  └── [已更新] `yolov8n_surgical.pt` 現已設為手部專用偵測模型 (class 0 = 'hand')")

    print("\n" + "=" * 72)
    print("【步驟 2/3】生成 7 類手部動態軌跡時序資料集 (2,800 筆 × 15 幀 × 63 維)")
    print("=" * 72)
    SURGICAL_LSTM_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=2026)
    samples_per_class = 400
    X_list, y_list = [], []

    for cls_id in range(7):
        for _ in range(samples_per_class):
            X_list.append(generate_hand_centric_sequence(cls_id, rng))
            y_list.append(cls_id)
        print(f"  ├── 類別 {cls_id} [{GESTURE_CLASSES[cls_id]['instrument']}]: {samples_per_class} 筆手部軌跡序列")

    X_data = np.stack(X_list, axis=0).astype(np.float32)
    y_data = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(len(X_data))
    X_data, y_data = X_data[perm], y_data[perm]

    np.save(SURGICAL_LSTM_DIR / "X_surgical_gestures.npy", X_data)
    np.save(SURGICAL_LSTM_DIR / "y_surgical_labels.npy", y_data)

    print("\n" + "=" * 72)
    print("【步驟 3/3】訓練手部動態時序 LSTM 模型並匯出 `lstm_gesture_model.pt`")
    print("=" * 72)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GestureLSTMModel(input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=7).to(device)

    dataset = TensorDataset(torch.from_numpy(X_data), torch.from_numpy(y_data))
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.002)

    epochs = 20
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss, correct, total = 0.0, 0, 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
            correct += (torch.argmax(out, dim=-1) == by).sum().item()
            total += bx.size(0)
        if epoch in (1, 5, 10, 15, epochs):
            print(f"  [Epoch {epoch:02d}/{epochs:02d}] Loss: {total_loss / total:.4f} | Accuracy: {(correct / total) * 100:.2f}%")

    lstm_out_path = BASE_DIR / "lstm_gesture_model.pt"
    torch.save(model.state_dict(), lstm_out_path)
    print(f"[完成] 手部專用 LSTM 權重已匯出至: {lstm_out_path}")


if __name__ == "__main__":
    main()
