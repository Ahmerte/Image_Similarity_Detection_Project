"""Streamlit interface. Run with:  streamlit run app.py"""

from pathlib import Path

import cv2
import streamlit as st

from evaluation.make_dataset import brightness, crop_center, jpeg, rotate, scale, text_overlay
from similarity import DUPLICATE_THRESHOLD, compare_images, mse_score, phash_score
from similarity.pipeline import W_HIST, W_INLIER, W_SSIM, draw_matches, draw_overlay
from similarity.preprocessing import decode_image, load_image

SAMPLES = Path(__file__).parent / "samples"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

st.set_page_config(page_title="Image Similarity Detection", page_icon="🔍", layout="wide")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def label(path):
    return path.stem.replace("_", " ").capitalize()


def read_upload(column, title):
    """File uploader that reports an unreadable file instead of crashing."""
    file = column.file_uploader(title, type=IMAGE_TYPES)
    if file is None:
        return None
    try:
        return decode_image(file.getvalue())
    except ValueError as err:
        column.error(f"Could not open {file.name}: {err}.")
        return None


# ---------- sidebar: settings ----------

def reset_settings():
    st.session_state.update(w_in=W_INLIER, w_ss=W_SSIM, w_hi=W_HIST, thr=int(DUPLICATE_THRESHOLD))


if "thr" not in st.session_state:
    reset_settings()

with st.sidebar:
    st.header("Settings")
    st.caption("How much each measurement counts towards the score")
    w_in = st.slider("Matched points", 0.0, 1.0, step=0.05, key="w_in",
                     help="Share of keypoints found in both images that agree on one alignment (RANSAC inliers)")
    w_ss = st.slider("Structure (SSIM)", 0.0, 1.0, step=0.05, key="w_ss",
                     help="How alike the shapes and textures are after alignment")
    w_hi = st.slider("Colour histogram", 0.0, 1.0, step=0.05, key="w_hi",
                     help="How alike the overall colours are")
    threshold = st.slider("Same-image threshold", 0, 100, key="thr",
                          help="Scores at or above this value are reported as the same image")
    st.button("Reset to defaults", on_click=reset_settings)
    total = w_in + w_ss + w_hi
    if total == 0:
        st.error("At least one weight must be above 0.")
        st.stop()
    weights = (w_in / total, w_ss / total, w_hi / total)

# ---------- choose the two images ----------

st.title("Image Similarity Detection")
st.write("Are these two pictures the same image, even if one was rotated, resized, cropped or edited?")

mode = st.radio("Input", ["Try an example", "Edit one image", "Upload two images"],
                horizontal=True, label_visibility="collapsed")
sample_files = sorted(SAMPLES.glob("*.jpg"))
img_a = img_b = None

if mode == "Try an example":
    examples = {
        "Rotated copy": ("parrots.jpg", "edited/parrots_rotated.jpg"),
        "Cropped copy": ("houses.jpg", "edited/houses_cropped.jpg"),
        "Copy with text added": ("plane.jpg", "edited/plane_text.jpg"),
        "Rotated, resized and cropped copy": ("motorbikes.jpg", "edited/motorbikes_combo.jpg"),
        "Two different lighthouses": ("lighthouse_1.jpg", "lighthouse_2.jpg"),
        "Unrelated photos": ("parrots.jpg", "window.jpg"),
    }
    a, b = examples[st.selectbox("Example", list(examples))]
    img_a, img_b = load_image(SAMPLES / a), load_image(SAMPLES / b)

elif mode == "Edit one image":
    c1, c2 = st.columns(2)
    choice = c1.selectbox("Original", [*sample_files, None],
                          format_func=lambda p: label(p) if p else "Upload my own…")
    img_a = load_image(choice) if choice else read_upload(c1, "Original image")
    with c2:
        s1, s2 = st.columns(2)
        angle = s1.slider("Rotate (degrees)", 0, 180, 25, 5)
        size = s2.slider("Resize (%)", 20, 200, 100, 10)
        keep = s1.slider("Keep after crop (%)", 30, 100, 100, 5)
        light = s2.slider("Brightness", -100, 100, 0, 10)
        quality = s1.slider("JPEG quality", 5, 100, 100, 5)
        text = s2.text_input("Text on image", "")
    if img_a is not None:
        img_b = img_a
        if text:
            img_b = text_overlay(img_b, text)
        if light:
            img_b = brightness(img_b, light)
        if angle:
            img_b = rotate(img_b, angle)
        if keep < 100:
            img_b = crop_center(img_b, keep / 100)
        if size != 100:
            img_b = scale(img_b, size / 100)
        if quality < 100:
            img_b = jpeg(img_b, quality)

else:
    c1, c2 = st.columns(2)
    img_a = read_upload(c1, "Image A (original)")
    img_b = read_upload(c2, "Image B (to compare)")

if img_a is None or img_b is None:
    st.info("Choose both images to see the comparison.")
    st.stop()

# ---------- compare ----------

with st.spinner("Comparing..."):
    res = compare_images(img_a, img_b, weights=weights)

same = res.score >= threshold
left, mid, right = st.columns([2, 2, 1.6], gap="large")
left.image(rgb(img_a), caption=f"A · {img_a.shape[1]} × {img_a.shape[0]} px", width="stretch")
mid.image(rgb(img_b), caption=f"B · {img_b.shape[1]} × {img_b.shape[0]} px", width="stretch")
with right:
    st.metric("Similarity score", f"{res.score:.0f} / 100")
    st.progress(res.score / 100)
    if same:
        st.success("**Same image**")
    else:
        st.warning("**Different images**")
    st.caption(f"Threshold: {threshold}")

if not res.aligned and res.score < 100:
    st.info(f"The images could not be lined up ({res.reason.lower()}), so the score is limited to 20. "
            "Similar colours alone are not enough to call two images the same.")

# ---------- explanation ----------

st.subheader("Why this score?")
t1, t2, t3, t4 = st.tabs(["Matched points", "Aligned overlay", "Score breakdown", "Simple methods"])

with t1:
    if res.n_inliers:
        st.image(rgb(draw_matches(res)), width="stretch",
                 caption=f"{res.n_inliers} points agree on one alignment (up to 80 are drawn)")
    else:
        st.write("No reliable matching points were found.")

with t2:
    overlay = draw_overlay(res)
    if overlay is not None:
        st.image(rgb(overlay), width="stretch",
                 caption="B turned back and laid over A. The yellow line marks the shared area. "
                         "A sharp picture means a good alignment.")
    else:
        st.write("There is no overlay because the images could not be lined up.")

with t3:
    parts = [("Matched points", res.inlier_ratio, weights[0]),
             ("Structure (SSIM)", res.ssim, weights[1]),
             ("Colour histogram", res.hist_corr, weights[2])]
    st.table([{"Measurement": n, "Value (0 to 1)": f"{v:.2f}", "Weight": f"{w:.2f}",
               "Points": f"{100 * v * w:.1f}"} for n, v, w in parts])
    st.write(f"Final score: **{res.score:.1f}**")

with t4:
    st.write("Two simpler methods on the same pair, for comparison:")
    b1, b2 = st.columns(2)
    b1.metric("Pixel by pixel (MSE)", f"{mse_score(img_a, img_b):.0f} / 100")
    b2.metric("Perceptual hash (pHash)", f"{phash_score(img_a, img_b):.0f} / 100")
    st.caption("These scales are not directly comparable with our score: "
               "unrelated photos average about 50 with pHash and about 5 with our method.")
