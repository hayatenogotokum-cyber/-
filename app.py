
import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Candle Image Lab",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Candle Image Lab")
st.caption("架空ローソク足の画像認識・学習アプリ")

st.info(
    "このアプリは画像認識の学習用です。"
    "実際の相場分析や売買予測は行いません。"
)

st.sidebar.header("画像設定")

count = st.sidebar.slider(
    "生成するローソク足の数",
    10, 100, 40
)

seed = st.sidebar.number_input(
    "画像生成番号",
    min_value=1,
    max_value=99999,
    value=42
)

def create_chart(n, seed):
    rng = np.random.default_rng(seed)

    values = [100.0]

    for _ in range(n):
        values.append(
            values[-1] + rng.normal(0, 2)
        )

    fig, ax = plt.subplots(figsize=(12, 5))

    for i in range(n):
        o = values[i]
        c = values[i + 1]

        high = max(o, c) + rng.uniform(0.2, 2)
        low = min(o, c) - rng.uniform(0.2, 2)

        color = "green" if c >= o else "red"

        ax.plot(
            [i, i], [low, high],
            color=color, linewidth=1
        )

        ax.add_patch(
            plt.Rectangle(
                (i - 0.3, min(o, c)),
                0.6,
                max(abs(c - o), 0.08),
                color=color
            )
        )

    ax.set_title("Synthetic Candlestick Chart")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Artificial value")
    ax.grid(alpha=0.2)

    return fig

st.header("① 架空チャートの生成")

fig = create_chart(count, int(seed))

st.pyplot(fig)

st.divider()

st.header("② 画像アップロード")

uploaded = st.file_uploader(
    "画像認識を試す画像を選択",
    type=["png", "jpg", "jpeg"]
)

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")
    arr = np.array(image)

    st.image(
        image,
        caption="アップロード画像",
        use_container_width=True
    )

    hsv = cv2.cvtColor(
        arr,
        cv2.COLOR_RGB2HSV
    )

    red1 = cv2.inRange(
        hsv,
        np.array([0, 50, 50]),
        np.array([12, 255, 255])
    )

    red2 = cv2.inRange(
        hsv,
        np.array([168, 50, 50]),
        np.array([179, 255, 255])
    )

    red = cv2.bitwise_or(red1, red2)

    green = cv2.inRange(
        hsv,
        np.array([35, 50, 50]),
        np.array([95, 255, 255])
    )

    red_pixels = int(
        np.count_nonzero(red)
    )

    green_pixels = int(
        np.count_nonzero(green)
    )

    st.subheader("③ 色の認識結果")

    a, b = st.columns(2)

    a.metric("赤色ピクセル", red_pixels)
    b.metric("緑色ピクセル", green_pixels)

    st.subheader("④ 検出マスク")

    c1, c2 = st.columns(2)

    c1.image(
        red,
        caption="赤色の検出",
        use_container_width=True
    )

    c2.image(
        green,
        caption="緑色の検出",
        use_container_width=True
    )

    st.subheader("⑤ 分析データ")

    df = pd.DataFrame({
        "項目": [
            "画像幅",
            "画像高さ",
            "赤色ピクセル数",
            "緑色ピクセル数"
        ],
        "結果": [
            arr.shape[1],
            arr.shape[0],
            red_pixels,
            green_pixels
        ]
    })

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "分析結果をCSV保存",
        df.to_csv(index=False).encode("utf-8-sig"),
        file_name="image_analysis.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "Candle Image Lab Ver.1.0 | 教育・画像処理実験用"
)
