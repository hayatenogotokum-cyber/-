
import streamlit as st
import numpy as np
import cv2
import pandas as pd
from PIL import Image

# ==================================================
# FX CHART AI Ver.2
# 画像認識・ローソク足形状・トレンド・反発候補分析
# ==================================================

st.set_page_config(
    page_title="FX Chart AI Ver.2",
    page_icon="📈",
    layout="wide"
)

st.title("📈 FX CHART AI")
st.caption("Image Analysis Dashboard | Version 2.0")

st.info(
    "研究・検証用の画像分析システムです。"
    "画像処理による特徴抽出を行います。"
    "売買予測や売買指示を行うものではありません。"
)

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.header("分析設定")

bull_color = st.sidebar.selectbox(
    "陽線の色",
    ["緑", "赤"]
)

bull_hsv = {
    "緑": ([35, 55, 45], [95, 255, 255]),
    "赤": None
}

st.sidebar.caption(
    "赤色は自動的にHSVの2範囲で検出します。"
)

min_height = st.sidebar.slider(
    "ローソク足候補の最小高さ",
    5, 40, 10
)

min_area = st.sidebar.slider(
    "最小検出ピクセル数",
    3, 50, 8
)

# ==================================================
# IMAGE UPLOAD
# ==================================================

uploaded = st.file_uploader(
    "チャート画像をアップロード",
    type=["png", "jpg", "jpeg"]
)

if uploaded is None:
    st.markdown("### 使い方")
    st.write("1. FXチャートのスクリーンショットを用意")
    st.write("2. 画像をアップロード")
    st.write("3. AI画像分析を実行")
    st.stop()

pil_image = Image.open(uploaded).convert("RGB")
original = np.array(pil_image)

# 大きな画像を縮小
if original.shape[1] > 1800:
    scale = 1800 / original.shape[1]
    original = cv2.resize(
        original,
        (int(original.shape[1] * scale),
         int(original.shape[0] * scale))
    )

H, W = original.shape[:2]

# ==================================================
# IMAGE CROP
# ==================================================

st.subheader("① 分析範囲の設定")
st.caption(
    "チャート部分だけを分析すると検出精度が改善する場合があります。"
)

c1, c2 = st.columns(2)

with c1:
    top = st.slider("上端を除外 (%)", 0, 70, 10)
    left = st.slider("左端を除外 (%)", 0, 70, 5)

with c2:
    bottom = st.slider("下端を除外 (%)", 0, 70, 10)
    right = st.slider("右端を除外 (%)", 0, 70, 5)

y1 = int(H * top / 100)
y2 = int(H * (100 - bottom) / 100)
x1 = int(W * left / 100)
x2 = int(W * (100 - right) / 100)

if y2 <= y1 or x2 <= x1:
    st.error("分析範囲が小さすぎます。")
    st.stop()

img = original[y1:y2, x1:x2].copy()

if img.shape[0] < 30 or img.shape[1] < 30:
    st.error("画像が小さすぎます。")
    st.stop()

st.image(img, caption="分析対象範囲", use_container_width=True)

# ==================================================
# COLOR DETECTION
# ==================================================

hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

red1 = cv2.inRange(
    hsv,
    np.array([0, 55, 45]),
    np.array([12, 255, 255])
)

red2 = cv2.inRange(
    hsv,
    np.array([168, 55, 45]),
    np.array([179, 255, 255])
)

red_mask = cv2.bitwise_or(red1, red2)

green_mask = cv2.inRange(
    hsv,
    np.array([35, 55, 45]),
    np.array([95, 255, 255])
)

blue_mask = cv2.inRange(
    hsv,
    np.array([90, 55, 45]),
    np.array([135, 255, 255])
)

if bull_color == "緑":
    bull_mask = green_mask
    bear_mask = red_mask
else:
    bull_mask = red_mask
    bear_mask = green_mask

# ==================================================
# CANDLE DETECTION
# ==================================================

def detect_candles(mask, direction):

    # 縦方向の細かいノイズを除去
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, 3)
    )

    cleaned = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    count, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            cleaned,
            connectivity=8
        )
    )

    found = []

    for i in range(1, count):

        x, y, w, h, area = stats[i]

        if h < min_height:
            continue

        if area < min_area:
            continue

        if w > 35 or h > img.shape[0] * 0.8:
            continue

        # 元画像の色マスクから実体候補を探す
        region = mask[y:y+h, x:x+w]

        row_counts = np.count_nonzero(
            region > 0,
            axis=1
        )

        threshold = max(1, int(w * 0.5))

        body_rows = np.where(
            row_counts >= threshold
        )[0]

        if len(body_rows) == 0:
            continue

        body_top = int(body_rows[0])
        body_bottom = int(body_rows[-1])

        body_height = max(
            1, body_bottom - body_top + 1
        )

        total_height = int(h)

        upper_wick = body_top
        lower_wick = total_height - body_bottom - 1

        wick_ratio = (
            upper_wick + lower_wick
        ) / body_height

        body_ratio = body_height / total_height

        found.append({
            "x": int(x + w / 2),
            "y_high": int(y),
            "y_low": int(y + h),
            "body_top": int(y + body_top),
            "body_bottom": int(y + body_bottom),
            "body_height": body_height,
            "height": total_height,
            "upper_wick": upper_wick,
            "lower_wick": lower_wick,
            "wick_ratio": wick_ratio,
            "body_ratio": body_ratio,
            "direction": direction,
            "width": int(w)
        })

    return found


candles = (
    detect_candles(bull_mask, "陽線候補")
    + detect_candles(bear_mask, "陰線候補")
)

# 横位置で並べる
candles.sort(key=lambda c: c["x"])

# 近接した重複候補を除去
filtered = []

for candle in candles:

    if filtered and candle["x"] - filtered[-1]["x"] < 4:
        if candle["height"] > filtered[-1]["height"]:
            filtered[-1] = candle
    else:
        filtered.append(candle)

candles = filtered

# ==================================================
# ANALYSIS
# ==================================================

st.divider()
st.subheader("② ローソク足分析")

if len(candles) < 3:
    st.error(
        "ローソク足を十分に検出できませんでした。"
        "分析範囲や画像の配色を確認してください。"
    )
    st.stop()

df = pd.DataFrame(candles)

bull_count = int(
    (df["direction"] == "陽線候補").sum()
)

bear_count = int(
    (df["direction"] == "陰線候補").sum()
)

unknown = len(df) - bull_count - bear_count

a, b, c = st.columns(3)

a.metric("検出候補", len(df))
b.metric("陽線候補", bull_count)
c.metric("陰線候補", bear_count)

st.write("### 実体とヒゲ")

d1, d2 = st.columns(2)

d1.metric(
    "平均実体比率",
    f"{df['body_ratio'].mean() * 100:.1f}%"
)

d2.metric(
    "平均ヒゲ比率",
    f"{df['wick_ratio'].mean():.2f}"
)

# ==================================================
# CANDLE SHAPE ANALYSIS
# ==================================================

st.subheader("③ ローソク足の形状")

patterns = []

for i, candle in enumerate(candles):

    name = "通常形状"
    explanation = "特徴的な形状は未検出"

    if candle["body_ratio"] <= 0.22:
        name = "小さな実体"
        explanation = "実体が小さく、方向感が弱い可能性"

    elif candle["wick_ratio"] >= 2.0:

        if candle["lower_wick"] > candle["upper_wick"] * 1.5:
            name = "長い下ヒゲ"
            explanation = "下方向への動きが戻された形状"

        elif candle["upper_wick"] > candle["lower_wick"] * 1.5:
            name = "長い上ヒゲ"
            explanation = "上方向への動きが戻された形状"

    patterns.append({
        "位置": i + 1,
        "形状": name,
        "説明": explanation
    })

pattern_df = pd.DataFrame(patterns)

st.dataframe(
    pattern_df.tail(30),
    use_container_width=True,
    hide_index=True
)

# ==================================================
# TREND ANALYSIS
# ==================================================

st.subheader("④ トレンド分析")

# 画像上のY座標は小さいほど上
# ローソク足の中心位置の傾きを調べる

centers_y = (
    df["y_high"].to_numpy()
    + df["y_low"].to_numpy()
) / 2

x_positions = np.arange(len(centers_y))

slope = np.polyfit(
    x_positions,
    centers_y,
    1
)[0]

if slope < -0.3:
    trend = "上昇方向の配置"
elif slope > 0.3:
    trend = "下降方向の配置"
else:
    trend = "横ばい方向の配置"

st.metric("画像上の配置傾向", trend)

st.caption(
    "これは画像内のローソク足中心位置の傾きです。"
    "価格のトレンドを確定するものではありません。"
)

# ==================================================
# SUPPORT / RESISTANCE CANDIDATES
# ==================================================

st.subheader("⑤ 反発候補の位置")

# 高値・安値が近い画像上の高さに集中しているかを調べる
levels = []

for kind, values in [
    ("高値候補", df["y_high"].to_numpy()),
    ("安値候補", df["y_low"].to_numpy())
]:

    bins = np.arange(0, img.shape[0] + 15, 15)

    hist, edges = np.histogram(
        values,
        bins=bins
    )

    for j, count in enumerate(hist):

        if count >= 3:
            center = (edges[j] + edges[j+1]) / 2

            levels.append({
                "種類": kind,
                "画像上の位置": round(float(center), 1),
                "近い位置にある候補数": int(count)
            })

if levels:
    levels_df = pd.DataFrame(levels)

    st.dataframe(
        levels_df,
        use_container_width=True,
        hide_index=True
    )
else:
    st.write(
        "複数の高値・安値が集中する位置は検出されませんでした。"
    )

st.caption(
    "価格軸の数値は読み取っていないため、"
    "反発候補は画像上の高さから推定したものです。"
)

# ==================================================
# VISUALIZATION
# ==================================================

st.divider()
st.subheader("⑥ 検出結果の可視化")

result = img.copy()

for candle in candles:

    x = candle["x"]
    y1 = candle["y_high"]
    y2 = candle["y_low"]

    if candle["direction"] == "陽線候補":
        color = (0, 220, 0)
    else:
        color = (255, 60, 60)

    cv2.rectangle(
        result,
        (x - 3, y1),
        (x + 3, y2),
        color,
        1
    )

    cv2.circle(
        result,
        (x, int((y1 + y2) / 2)),
        2,
        color,
        -1
    )

st.image(
    result,
    caption="検出されたローソク足候補",
    use_container_width=True
)

# ==================================================
# DATA
# ==================================================

st.subheader("⑦ 検出データ")

display_df = df[
    [
        "direction",
        "height",
        "body_height",
        "upper_wick",
        "lower_wick",
        "wick_ratio",
        "body_ratio"
    ]
].copy()

display_df.columns = [
    "方向候補",
    "全体高さ",
    "実体高さ",
    "上ヒゲ",
    "下ヒゲ",
    "ヒゲ比率",
    "実体比率"
]

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

csv = display_df.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    "分析データをCSV保存",
    data=csv,
    file_name="fx_chart_analysis_v2.csv",
    mime="text/csv"
)

st.success("Ver.2の画像分析が終了しました。")

st.caption(
    "研究用の試作です。色、画像解像度、チャート表示形式によって"
    "検出結果が変化します。"
)
