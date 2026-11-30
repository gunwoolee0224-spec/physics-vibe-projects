from __future__ import annotations

import os
import tempfile
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="모형 자동차 제동거리 분석기", page_icon="🚗", layout="wide")
st.title("🚗 스마트폰 영상 기반 모형 자동차 제동거리 분석기")
st.caption("영상에서 자동차의 위치를 추적해 속도·감속도·제동거리를 추정하는 물리 실험 도구")

with st.expander("실험 방법 및 측정 전 확인", expanded=True):
    st.markdown("""
    1. 모형 자동차가 옆으로 움직이도록 카메라를 고정하고 촬영합니다.
    2. 자동차에 주변과 구별되는 색상의 스티커를 붙이면 추적이 쉬워집니다.
    3. 영상에 자 또는 길이 기준물을 함께 촬영하고, 아래에서 픽셀 환산값을 설정합니다.
    4. 자동차가 움직이는 동안 카메라가 움직이지 않도록 하고, 가능한 한 일정한 프레임 속도로 촬영합니다.
    """)
    st.warning("교육용 모형 실험 분석 도구입니다. 실제 차량의 제동 성능이나 도로 안전 판단에 사용하지 마세요.")

video = st.file_uploader("실험 영상 업로드 (MP4, MOV, AVI)", type=["mp4", "mov", "avi", "m4v"])
col_a, col_b, col_c = st.columns(3)
with col_a:
    px_per_meter = st.number_input("1 m에 해당하는 픽셀 수", min_value=1.0, value=500.0, step=10.0)
with col_b:
    min_area = st.number_input("추적 대상 최소 면적 (pixel²)", min_value=1, value=100, step=10)
with col_c:
    frame_limit = st.number_input("분석할 최대 프레임 수", min_value=30, max_value=5000, value=1200, step=100)

st.subheader("추적할 자동차 색상 설정 (HSV)")
st.caption("색상 스티커의 색에 맞춰 범위를 조정하세요.")
h1, h2, s1, s2, v1, v2 = st.columns(6)
with h1: h_min = st.slider("H 최소", 0, 179, 0)
with h2: h_max = st.slider("H 최대", 0, 179, 179)
with s1: s_min = st.slider("S 최소", 0, 255, 80)
with s2: s_max = st.slider("S 최대", 0, 255, 255)
with v1: v_min = st.slider("V 최소", 0, 255, 60)
with v2: v_max = st.slider("V 최대", 0, 255, 255)


def analyze_video(uploaded_file: Any) -> tuple[pd.DataFrame, float, tuple[int, int], np.ndarray | None]:
    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name
    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        cap.release()
        os.unlink(temp_path)
        raise RuntimeError("영상을 열 수 없습니다. MP4 형식의 영상으로 다시 시도해 주세요.")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows: list[dict[str, float]] = []
    preview = None
    idx = 0
    kernel = np.ones((5, 5), np.uint8)
    try:
        while idx < int(frame_limit):
            ok, frame = cap.read()
            if not ok:
                break
            if preview is None:
                preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
            upper = np.array([h_max, s_max, v_max], dtype=np.uint8)
            mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                area = float(cv2.contourArea(contour))
                if area >= float(min_area):
                    moments = cv2.moments(contour)
                    if moments["m00"] > 0:
                        x = moments["m10"] / moments["m00"]
                        y = moments["m01"] / moments["m00"]
                        rows.append({"frame": idx, "time_s": idx / fps, "x_px": x, "y_px": y,
                                     "area_px2": area, "x_m": x / px_per_meter,
                                     "y_m": (height - y) / px_per_meter})
            idx += 1
    finally:
        cap.release()
        try:
            os.unlink(temp_path)
        except OSError:
            pass
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("time_s").drop_duplicates("time_s").reset_index(drop=True)
        if len(df) >= 3:
            df["x_m_smooth"] = df["x_m"].rolling(3, center=True, min_periods=1).mean()
            df["y_m_smooth"] = df["y_m"].rolling(3, center=True, min_periods=1).mean()
            t = df["time_s"].to_numpy()
            df["vx_m_s"] = np.gradient(df["x_m_smooth"].to_numpy(), t)
            df["vy_m_s"] = np.gradient(df["y_m_smooth"].to_numpy(), t)
            df["speed_m_s"] = np.sqrt(df["vx_m_s"] ** 2 + df["vy_m_s"] ** 2)
            df["ax_m_s2"] = np.gradient(df["vx_m_s"].to_numpy(), t)
            df["ay_m_s2"] = np.gradient(df["vy_m_s"].to_numpy(), t)
            df["accel_m_s2"] = np.sqrt(df["ax_m_s2"] ** 2 + df["ay_m_s2"] ** 2)
        else:
            for col in ["vx_m_s", "vy_m_s", "speed_m_s", "ax_m_s2", "ay_m_s2", "accel_m_s2"]:
                df[col] = np.nan
    return df, fps, (width, height), preview


if video is None:
    st.info("영상을 업로드하면 분석을 시작할 수 있습니다.")
else:
    st.video(video)
    if st.button("영상 분석 시작", type="primary", use_container_width=True):
        with st.spinner("영상의 프레임을 분석하고 있습니다..."):
            try:
                data, fps, size, first_frame = analyze_video(video)
                st.session_state["braking_data"] = data
                st.session_state["braking_fps"] = fps
                st.session_state["braking_size"] = size
                st.session_state["braking_preview"] = first_frame
            except Exception as exc:
                st.error(f"분석 중 오류가 발생했습니다: {exc}")

if "braking_data" in st.session_state:
    data = st.session_state["braking_data"]
    if data.empty:
        st.error("추적 대상이 검출되지 않았습니다. HSV 범위를 조정하거나 색상 스티커를 붙여 다시 촬영해 주세요.")
    elif len(data) < 3:
        st.warning("검출된 위치 데이터가 3개 미만입니다.")
        st.dataframe(data, use_container_width=True)
    else:
        st.success(f"총 {len(data):,}개 프레임에서 위치를 검출했습니다. 영상 FPS: {st.session_state['braking_fps']:.2f}")
        c1, c2, c3 = st.columns(3)
        c1.metric("최고 추정 속도", f"{data['speed_m_s'].max():.3f} m/s")
        c2.metric("최고 추정 가속도 크기", f"{data['accel_m_s2'].max():.3f} m/s²")
        c3.metric("분석 구간", f"{data['time_s'].iloc[-1] - data['time_s'].iloc[0]:.2f} s")
        left, right = st.columns(2)
        with left:
            fig = px.line(data, x="x_m", y="y_m", title="자동차 이동 궤적",
                          labels={"x_m": "수평 위치 (m)", "y_m": "수직 위치 (m)"}, markers=True)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.line(data, x="time_s", y="speed_m_s", title="시간에 따른 속력",
                          labels={"time_s": "시간 (s)", "speed_m_s": "속력 (m/s)"})
            st.plotly_chart(fig, use_container_width=True)
        fig = px.line(data, x="time_s", y="accel_m_s2", title="시간에 따른 가속도 크기",
                      labels={"time_s": "시간 (s)", "accel_m_s2": "가속도 크기 (m/s²)"})
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("제동거리 구간 지정")
        t_min, t_max = float(data["time_s"].min()), float(data["time_s"].max())
        default_end = t_max
        default_start = max(t_min, default_end - min(2.0, default_end - t_min))
        q1, q2 = st.columns(2)
        with q1:
            start_t = st.number_input("감속 시작 시각 (s)", min_value=t_min, max_value=t_max,
                                      value=float(default_start), step=0.05, key="brake_start")
        with q2:
            end_t = st.number_input("정지 시각 (s)", min_value=t_min, max_value=t_max,
                                    value=float(default_end), step=0.05, key="brake_end")
        if end_t > start_t:
            start_row = data.iloc[(data["time_s"] - start_t).abs().argmin()]
            end_row = data.iloc[(data["time_s"] - end_t).abs().argmin()]
            distance = abs(float(end_row["x_m"] - start_row["x_m"]))
            st.metric("선택 구간의 수평 이동 거리(제동거리 근사)", f"{distance:.3f} m")
            st.caption("선택한 두 시각에 가장 가까운 좌표 사이의 수평 거리입니다. 구간 끝에서 실제로 정지했는지 영상을 확인하세요.")
        else:
            st.warning("정지 시각은 감속 시작 시각보다 뒤여야 합니다.")
        st.dataframe(data, use_container_width=True)
        st.download_button("분석 결과 CSV 다운로드", data.to_csv(index=False).encode("utf-8-sig"),
                           file_name="braking_analysis.csv", mime="text/csv")

st.divider()
st.caption("측정 오차 요인: 카메라 원근, 픽셀 환산 기준, 모션 블러, 프레임 누락, 색상 오검출, 미분 과정의 노이즈")
