import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Hides GPU/CUDA warnings

import gradio as gr
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

# ──────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────
# ⚠️ UPDATE THIS to the actual path of your saved model file
MODEL_PATH = r"C:\Users\abuba\Downloads\Natural Scenes Classifier\final_ResNet50_fixed.h5"
IMAGE_SIZE = (224, 224)  # matches the dataset's native image size

# Exact class order given in the dataset description
CLASS_NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

CLASS_EMOJI = {
    'buildings': '🏙️',
    'forest': '🌲',
    'glacier': '🧊',
    'mountain': '⛰️',
    'sea': '🌊',
    'street': '🛣️',
}

assert len(CLASS_NAMES) == 6, f"Expected 6 classes, got {len(CLASS_NAMES)}"

# ──────────────────────────────────────────────
# 2. LOAD SAVED MODEL (no retraining)
# ──────────────────────────────────────────────
model = keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")
print(f"   Input shape : {model.input_shape}")

# ──────────────────────────────────────────────
# 3. PREDICTION FUNCTION
# ──────────────────────────────────────────────
def classify_scene(img):
    if img is None:
        empty_card = "<div class='result-placeholder'>Upload a photo to see a prediction here.</div>"
        return empty_card, {}

    # Preprocessing: resize + batch dimension + scale to [0,1].
    # ⚠️ Verify this matches your training pipeline. If your model was trained
    # on raw [0,255] pixels instead, remove the /255.0 line — test both against
    # a known image if predictions look off, the same way we diagnosed the
    # waste classifier earlier (double-normalization silently breaks predictions).
    img_resized = image.array_to_img(img).resize(IMAGE_SIZE)
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
  

    predictions = model.predict(img_array, verbose=0)[0]

    all_probs = {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}

    top_idx = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[top_idx]
    confidence = float(predictions[top_idx]) * 100
    emoji = CLASS_EMOJI.get(predicted_class, "🖼️")

    top3_idx = np.argsort(predictions)[::-1][:3]
    rows_html = ""
    for rank, idx in enumerate(top3_idx, start=1):
        cls = CLASS_NAMES[idx]
        pct = float(predictions[idx]) * 100
        rows_html += f"""
        <div class="rank-row">
            <span class="rank-badge">#{rank}</span>
            <span class="rank-emoji">{CLASS_EMOJI.get(cls, '🖼️')}</span>
            <span class="rank-name">{cls}</span>
            <span class="rank-pct">{pct:.1f}%</span>
            <div class="rank-bar-track">
                <div class="rank-bar-fill" style="width:{pct:.1f}%;"></div>
            </div>
        </div>
        """

    result_html = f"""
    <div class="result-card">
        <div class="result-top">
            <div class="result-emoji">{emoji}</div>
            <div>
                <div class="result-label">Predicted Scene</div>
                <div class="result-class">{predicted_class}</div>
            </div>
            <div class="result-confidence">
                <div class="conf-value">{confidence:.1f}%</div>
                <div class="conf-label">confidence</div>
            </div>
        </div>
        <div class="result-divider"></div>
        <div class="result-subtitle">Top 3 Predictions</div>
        {rows_html}
    </div>
    """

    return result_html, all_probs


# ──────────────────────────────────────────────
# 4. THEME + CUSTOM CSS (sky/horizon identity)
# ──────────────────────────────────────────────
theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.sky,
    secondary_hue=gr.themes.colors.amber,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#0E1A24",
    body_background_fill_dark="#0E1A24",
    block_background_fill="#152534",
    block_background_fill_dark="#152534",
    block_border_color="#25394C",
    block_label_text_color="#C9D6E3",
    input_background_fill="#0E1A24",
    button_primary_background_fill="linear-gradient(90deg, #3E8FB0 0%, #62B6D9 100%)",
    button_primary_background_fill_hover="linear-gradient(90deg, #62B6D9 0%, #3E8FB0 100%)",
    button_primary_text_color="#0E1A24",
    body_text_color="#E8EFF5",
    block_title_text_color="#E8EFF5",
)

CUSTOM_CSS = """
#hero { text-align: center; padding: 28px 16px 8px 16px; }
#hero h1 {
    font-size: 2.1rem; font-weight: 800;
    background: linear-gradient(90deg, #E8EFF5 0%, #62B6D9 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
#hero p { color: #9AB0C2; font-size: 1.02rem; max-width: 640px; margin: 0 auto; }
#hero .badges { margin-top: 14px; display: flex; justify-content: center; gap: 8px; flex-wrap: wrap; }
.badge {
    background: #1C3145; border: 1px solid #25394C; color: #7FCBEF;
    padding: 4px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
}
.result-placeholder {
    text-align: center; color: #6B84A0; padding: 48px 12px; font-size: 0.95rem;
    border: 1.5px dashed #25394C; border-radius: 14px;
}
.result-card {
    background: linear-gradient(180deg, #17293C 0%, #12202E 100%);
    border: 1px solid #25394C; border-radius: 16px; padding: 20px 22px;
}
.result-top { display: flex; align-items: center; gap: 14px; }
.result-emoji { font-size: 2.6rem; line-height: 1; }
.result-label {
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
    color: #7C93AD; margin-bottom: 2px;
}
.result-class { font-size: 1.5rem; font-weight: 800; color: #F1F5FA; text-transform: capitalize; }
.result-confidence { margin-left: auto; text-align: right; }
.conf-value { font-size: 1.5rem; font-weight: 800; color: #7FCBEF; }
.conf-label {
    font-size: 0.72rem; color: #7C93AD; text-transform: uppercase; letter-spacing: 0.06em;
}
.result-divider { height: 1px; background: #25394C; margin: 16px 0 14px 0; }
.result-subtitle {
    font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;
    color: #7C93AD; margin-bottom: 10px;
}
.rank-row {
    display: grid; grid-template-columns: 28px 22px 1fr auto;
    align-items: center; gap: 10px; margin-bottom: 10px; position: relative;
}
.rank-badge { font-size: 0.72rem; font-weight: 700; color: #7C93AD; }
.rank-emoji { font-size: 1.05rem; }
.rank-name { font-weight: 600; color: #E8EFF5; text-transform: capitalize; font-size: 0.92rem; }
.rank-pct { font-weight: 700; color: #7FCBEF; font-size: 0.88rem; }
.rank-bar-track {
    grid-column: 1 / -1; height: 5px; background: #0E1A24;
    border-radius: 999px; overflow: hidden; margin-top: -4px;
}
.rank-bar-fill {
    height: 100%; background: linear-gradient(90deg, #3E8FB0, #8FDDF5); border-radius: 999px;
}
#footer-note { text-align: center; color: #5C7086; font-size: 0.8rem; padding: 18px 0 6px 0; }
"""

# ──────────────────────────────────────────────
# 5. BUILD GRADIO INTERFACE
# ──────────────────────────────────────────────
with gr.Blocks(theme=theme, css=CUSTOM_CSS, title="Natural Scenes Classifier") as demo:

    with gr.Column(elem_id="hero"):
        gr.HTML(
            """
            <h1>🌍 Natural Scenes Classifier</h1>
            <p>Upload any landscape or scene photo and this model sorts it into one of 6
            categories — trained on ~25K images of natural and urban scenes from around the world.</p>
            <div class="badges">
                <span class="badge">6 Classes</span>
                <span class="badge">~25K Training Images</span>
                <span class="badge">150×150 Input</span>
            </div>
            """
        )

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="numpy",
                label="Upload a Photo",
                sources=["upload", "webcam", "clipboard"],
                height=340,
            )
            submit_btn = gr.Button("🔍 Classify Scene", variant="primary", size="lg")

        with gr.Column(scale=1):
            result_html = gr.HTML(
                "<div class='result-placeholder'>Upload a photo to see a prediction here.</div>"
            )
            all_probs_output = gr.Label(num_top_classes=6, label="All Class Probabilities")

    gr.HTML(
        """
        <div id="footer-note">
            Buildings · Forest · Glacier · Mountain · Sea · Street
        </div>
        """
    )

    submit_btn.click(
        fn=classify_scene,
        inputs=image_input,
        outputs=[result_html, all_probs_output],
    )
    image_input.change(
        fn=classify_scene,
        inputs=image_input,
        outputs=[result_html, all_probs_output],
    )

# ──────────────────────────────────────────────
# 6. LAUNCH
# ──────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )