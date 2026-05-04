import io
import textwrap
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

SERVER_URL = "http://127.0.0.1:5000/predict"
HEALTH_URL = "http://127.0.0.1:5000/health"

st.set_page_config(page_title="Livestock Vision Studio", page_icon="🐄", layout="wide")


def _setup_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "backend_status" not in st.session_state:
        st.session_state.backend_status = "Unknown"
    if "batch_results" not in st.session_state:
        st.session_state.batch_results = []
    if "camera_enabled" not in st.session_state:
        st.session_state.camera_enabled = False


def _get_score(prediction):
    score = prediction.get("score")
    if isinstance(score, (float, int)):
        return float(score)
    confidence_text = str(prediction.get("confidence", "0%")).replace("%", "").strip()
    try:
        return float(confidence_text) / 100.0
    except ValueError:
        return 0.0


def _extract_chart_data(fusion_debug):
    labels, values = [], []
    for block_name in ["top3_base", "top3_transformer", "top3_arr", "top3_fusion"]:
        preds = fusion_debug.get(block_name, [])
        if preds:
            labels.append(block_name.replace("top3_", "").upper())
            values.append(_get_score(preds[0]))
    return labels, values


def _prediction_breed_chart_data(predictions):
    labels, values = [], []
    for pred in predictions[:3]:
        labels.append(pred.get("breed", "Unknown"))
        values.append(_get_score(pred))
    return labels, values


def _extract_accuracy_data(fusion_debug):
    accuracy_map = fusion_debug.get("accuracy_proxy", {})
    labels = ["BASE", "TRANSFORMER", "ARR", "FUSION"]
    values = [
        float(accuracy_map.get("base", 0.0)),
        float(accuracy_map.get("transformer", 0.0)),
        float(accuracy_map.get("arr", 0.0)),
        float(accuracy_map.get("fusion", 0.0)),
    ]
    return labels, values


def _check_backend_health():
    try:
        response = requests.get(HEALTH_URL, timeout=3)
        if response.status_code == 200:
            st.session_state.backend_status = "Online"
        else:
            st.session_state.backend_status = "Issue"
    except Exception:
        st.session_state.backend_status = "Offline"


def _add_history_entry(filename, result):
    top_pred = (result.get("predictions") or [{}])[0]
    st.session_state.history.append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "file": filename,
            "prediction_type": result.get("prediction_type", "Unknown"),
            "animal_type": result.get("animal_type", "N/A"),
            "top_breed": top_pred.get("breed", "N/A"),
            "top_confidence": top_pred.get("confidence", "N/A"),
            "full_result": result,
        }
    )
    st.session_state.history = st.session_state.history[-8:]


def _wrap_text(value, width):
    clean_value = str(value) if value is not None else ""
    return "\n".join(textwrap.wrap(clean_value, width=width)) if len(clean_value) > width else clean_value


def _chunk_records(records, chunk_size):
    for i in range(0, len(records), chunk_size):
        yield records[i : i + chunk_size]


def _build_pdf_report(history_items):
    pdf_buffer = io.BytesIO()
    with PdfPages(pdf_buffer) as pdf:
        fig_title = plt.figure(figsize=(11.69, 8.27), dpi=220)
        fig_title.suptitle("Livestock Vision Studio - Prediction Report", fontsize=20, fontweight="bold")
        ax_title = fig_title.add_subplot(111)
        ax_title.axis("off")
        ax_title.text(0.02, 0.85, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fontsize=12)
        ax_title.text(0.02, 0.79, f"Total records in session: {len(history_items)}", fontsize=12)
        ax_title.text(
            0.02,
            0.70,
            "This report includes all prediction records and confidence graphs for animal breed analysis.",
            fontsize=12,
        )
        ax_title.text(0.02, 0.58, "Sections:", fontsize=12, fontweight="bold")
        ax_title.text(0.04, 0.53, "1. Latest prediction graphs", fontsize=11)
        ax_title.text(0.04, 0.49, "2. Breed frequency analytics", fontsize=11)
        ax_title.text(0.04, 0.45, "3. Paginated prediction records", fontsize=11)
        pdf.savefig(fig_title, bbox_inches="tight", dpi=220)
        plt.close(fig_title)

        if history_items:
            latest = history_items[-1]
            latest_result = latest.get("full_result", {})
            preds = latest_result.get("predictions", [])
            fusion_debug = latest_result.get("fusion_debug", {})

            labels, values = _extract_chart_data(fusion_debug)
            breed_labels, breed_values = _prediction_breed_chart_data(preds)
            if not labels or not values:
                labels = ["TOP-1", "TOP-2", "TOP-3"]
                values = (breed_values + [0.0, 0.0, 0.0])[:3]

            fig_latest, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.69, 8.27), dpi=220)
            fig_latest.suptitle("Latest Prediction Graphs", fontsize=15, fontweight="bold")

            ax1.plot(labels, values, marker="o", linewidth=2.5, color="#1976d2")
            ax1.set_ylim(0, 1)
            ax1.set_ylabel("Top-1 Score")
            ax1.set_title("Fusion Stage Graph")
            ax1.grid(alpha=0.2)

            if breed_labels and breed_values:
                ax2.bar(breed_labels, breed_values, color=["#42a5f5", "#66bb6a", "#ffa726"])
                ax2.set_ylim(0, 1)
                ax2.set_title("Top Breed Probabilities")
                ax2.set_ylabel("Confidence")
                ax2.grid(axis="y", alpha=0.2)
            else:
                ax2.text(0.2, 0.5, "No breed graph data available", fontsize=12)
                ax2.axis("off")

            pdf.savefig(fig_latest, bbox_inches="tight", dpi=220)
            plt.close(fig_latest)

        if history_items:
            fig_history, ax3 = plt.subplots(figsize=(11.69, 8.27), dpi=220)
            fig_history.suptitle("Session Analytics", fontsize=16, fontweight="bold")

            breed_count = {}
            for item in history_items:
                breed = item.get("top_breed", "N/A")
                breed_count[breed] = breed_count.get(breed, 0) + 1

            ax3.bar(breed_count.keys(), breed_count.values(), color="#1f7acb")
            ax3.set_title("Top Breed Frequency")
            ax3.set_ylabel("Count")
            ax3.grid(axis="y", alpha=0.2)
            pdf.savefig(fig_history, bbox_inches="tight", dpi=220)
            plt.close(fig_history)

            table_headers = ["Time", "File", "Type", "Animal", "Top Breed", "Confidence"]
            records_per_page = 14
            total_pages = (len(history_items) + records_per_page - 1) // records_per_page

            for page_index, page_records in enumerate(_chunk_records(history_items, records_per_page), start=1):
                fig_records, ax_records = plt.subplots(figsize=(11.69, 8.27), dpi=220)
                ax_records.axis("off")
                ax_records.set_title(
                    f"All Prediction Records (Page {page_index}/{total_pages})",
                    fontsize=14,
                    fontweight="bold",
                    pad=12,
                )

                table_rows = []
                for item in page_records:
                    table_rows.append(
                        [
                            _wrap_text(item.get("timestamp", ""), 18),
                            _wrap_text(item.get("file", ""), 26),
                            _wrap_text(item.get("prediction_type", ""), 14),
                            _wrap_text(item.get("animal_type", ""), 12),
                            _wrap_text(item.get("top_breed", ""), 18),
                            _wrap_text(item.get("top_confidence", ""), 10),
                        ]
                    )

                table = ax_records.table(
                    cellText=table_rows,
                    colLabels=table_headers,
                    colWidths=[0.14, 0.31, 0.12, 0.12, 0.19, 0.12],
                    loc="center",
                    cellLoc="left",
                )
                table.auto_set_font_size(False)
                table.set_fontsize(8.5)
                table.scale(1, 1.9)

                for (row, col), cell in table.get_celld().items():
                    if row == 0:
                        cell.set_text_props(weight="bold", color="white")
                        cell.set_facecolor("#0f4c81")
                        cell.set_height(0.06)
                    else:
                        cell.set_facecolor("#f8fbff" if row % 2 == 0 else "#ffffff")
                        cell.set_edgecolor("#d6e3f5")

                pdf.savefig(fig_records, bbox_inches="tight", dpi=220)
                plt.close(fig_records)

    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


def _get_image_quality_metrics(image):
    gray = np.array(image.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # Lightweight sharpness proxy from average gradient magnitude.
    grad_x = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    grad_y = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    sharpness = float((grad_x + grad_y) / 2.0)

    brightness_score = min(max((brightness - 40.0) / 160.0, 0.0), 1.0)
    contrast_score = min(max(contrast / 64.0, 0.0), 1.0)
    sharpness_score = min(max(sharpness / 25.0, 0.0), 1.0)
    overall_score = 0.35 * brightness_score + 0.3 * contrast_score + 0.35 * sharpness_score

    if overall_score >= 0.75:
        verdict = "Excellent"
    elif overall_score >= 0.5:
        verdict = "Good"
    else:
        verdict = "Needs Improvement"

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "score": overall_score,
        "verdict": verdict,
    }


def _predict_from_bytes(image_bytes, filename, mime_type):
    files = {"file": (filename, image_bytes, mime_type or "image/png")}
    start_time = time.perf_counter()
    response = requests.post(SERVER_URL, files=files, timeout=60)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return response, latency_ms


def _parse_confidence_percent(confidence_text):
    clean = str(confidence_text).replace("%", "").strip()
    try:
        return float(clean)
    except ValueError:
        return 0.0


def _inject_styles():
    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at top, #f6fbff 0%, #eef5ff 45%, #e7f0ff 100%);
            }
            .glass-card {
                background: rgba(255, 255, 255, 0.92);
                border: 1px solid rgba(116, 140, 171, 0.2);
                border-radius: 18px;
                padding: 18px 20px;
                box-shadow: 0 10px 30px rgba(27, 67, 112, 0.08);
                margin-bottom: 14px;
            }
            .hero-wrap {
                background: linear-gradient(120deg, #0f4c81 0%, #1f7acb 55%, #61b4ff 100%);
                border-radius: 22px;
                padding: 24px 24px;
                color: #ffffff;
                margin-bottom: 14px;
                box-shadow: 0 12px 34px rgba(15, 76, 129, 0.24);
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 800;
                margin-bottom: 2px;
            }
            .hero-sub {
                opacity: 0.95;
                font-size: 1rem;
            }
            .pill {
                display: inline-block;
                padding: 4px 10px;
                margin-right: 7px;
                margin-top: 10px;
                border-radius: 999px;
                font-size: 0.82rem;
                background: rgba(255, 255, 255, 0.18);
                border: 1px solid rgba(255, 255, 255, 0.35);
            }
            .result-card {
                border-radius: 16px;
                padding: 12px 14px;
                background: #ffffff;
                border: 1px solid #e6eef9;
                margin-bottom: 10px;
            }
            .small-muted {
                font-size: 0.87rem;
                color: #48607b;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


_setup_state()
_check_backend_health()
_inject_styles()

status_color = {"Online": "green", "Offline": "red", "Issue": "orange"}.get(st.session_state.backend_status, "gray")
st.markdown(
    f"""
    <div class="hero-wrap">
        <div class="hero-title">Livestock Vision Studio</div>
        <div class="hero-sub">College-project ready UI with deep model insights and clear user workflow.</div>
        <span class="pill">Attractive Dashboard</span>
        <span class="pill">Smart Prediction History</span>
        <span class="pill">Downloadable Reports</span>
        <span class="pill">Backend: <span style="font-weight:700;color:{status_color};">{st.session_state.backend_status}</span></span>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predictions in Session", len(st.session_state.history))
m2.metric("Backend Status", st.session_state.backend_status)
m3.metric("Model Pipeline", "ARR + Transformer")
m4.metric("Supported Formats", "JPG/JPEG/PNG")

left_col, right_col = st.columns([1.05, 0.95], gap="large")
with left_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Upload & Analyze")
    uploaded_file = st.file_uploader(
        "Choose a livestock image",
        type=["jpg", "jpeg", "png"],
        help="Best results come from a clear side-profile image in good lighting.",
    )
    run_predict = st.button("Analyze Breed", type="primary", use_container_width=True)
    st.session_state.camera_enabled = st.checkbox("Enable Camera Mode", value=st.session_state.camera_enabled)
    camera_image = None
    run_camera_predict = False
    if st.session_state.camera_enabled:
        camera_image = st.camera_input("Capture from camera", key="camera_capture_input")
        run_camera_predict = st.button("Analyze Camera Image", use_container_width=True)
        if st.button("Turn Camera Off", use_container_width=True):
            st.session_state.camera_enabled = False
            st.rerun()
    st.caption("Tip: Use high-quality images for stronger confidence values.")
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Project Features")
    st.markdown(
        "- Modern dashboard-style user interface\n"
        "- Live backend health indicator\n"
        "- Prediction history for demo presentation\n"
        "- Single PDF report with records and charts\n"
        "- Confidence, fusion, and reliability charts"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Batch Analysis")
    batch_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_uploader",
        help="Analyze multiple images in one run for demo-ready comparisons.",
    )
    run_batch = st.button("Run Batch Prediction", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    quality_metrics = _get_image_quality_metrics(image)
    preview_col, guide_col = st.columns([1.2, 0.8], gap="large")
    with preview_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.image(image, caption="Image Preview", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with guide_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### Image Quality Estimator")
        q1, q2 = st.columns(2)
        q1.metric("Brightness", f"{quality_metrics['brightness']:.1f}")
        q2.metric("Contrast", f"{quality_metrics['contrast']:.1f}")
        q3, q4 = st.columns(2)
        q3.metric("Sharpness", f"{quality_metrics['sharpness']:.1f}")
        q4.metric("Quality", quality_metrics["verdict"])
        st.progress(float(quality_metrics["score"]))
        st.caption("This pre-check helps estimate if the image is suitable for accurate prediction.")
        st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None and run_predict:
    with st.spinner("Running gatekeeper + breed fusion pipeline..."):
        image = Image.open(uploaded_file)
        img_bytes = io.BytesIO()
        image.save(img_bytes, format="PNG")

        try:
            response, latency_ms = _predict_from_bytes(img_bytes.getvalue(), uploaded_file.name, uploaded_file.type)
            if response.status_code != 200:
                st.error(f"Server error ({response.status_code})")
                st.text(response.text)
            else:
                result = response.json()
                pred_type = result.get("prediction_type")
                _add_history_entry(uploaded_file.name, result)

                if pred_type == "Invalid Image":
                    st.warning(result.get("message", "Image rejected by gatekeeper."))
                    gk = result.get("gatekeeper", {})
                    st.info(f"Gatekeeper: {gk.get('label', 'N/A')} ({gk.get('confidence', 'N/A')})")
                elif pred_type in ["Breed", "Low Confidence"]:
                    preds = result.get("predictions", [])
                    top = preds[0] if preds else {}
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.subheader("Prediction Result")
                    info_col1, info_col2, info_col3 = st.columns(3)
                    info_col1.metric("Animal Type", result.get("animal_type", "N/A"))
                    info_col2.metric("Gatekeeper", result.get("gatekeeper_confidence", "N/A"))
                    info_col3.metric("Top Breed", top.get("breed", "N/A"))
                    st.caption(f"Inference latency: {latency_ms} ms")

                    if preds:
                        st.success(f"Best Match: {top.get('breed', 'N/A')} ({top.get('confidence', '0.00%' )})")
                        for idx, pred in enumerate(preds[:3], start=1):
                            score = _get_score(pred)
                            st.markdown(
                                f'<div class="result-card"><b>Rank {idx}: {pred.get("breed", "N/A")}</b><br>'
                                f'<span class="small-muted">Confidence: {pred.get("confidence", "0.00%")}</span></div>',
                                unsafe_allow_html=True,
                            )
                            st.progress(min(max(score, 0.0), 1.0))

                    if pred_type == "Low Confidence":
                        st.warning(result.get("message", "Low confidence result."))
                    st.markdown("</div>", unsafe_allow_html=True)

                    fusion_debug = result.get("fusion_debug", {})
                    breed_labels, breed_values = _prediction_breed_chart_data(preds)
                    labels, values = _extract_chart_data(fusion_debug)
                    acc_labels, acc_values = _extract_accuracy_data(fusion_debug)
                    if not labels or not values:
                        labels = ["TOP-1", "TOP-2", "TOP-3"]
                        values = (breed_values + [0.0, 0.0, 0.0])[:3]

                    if labels and values:
                        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                        tab1, tab2 = st.tabs(["Confidence Charts", "Model Details"])
                        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.0))
                        ax1.plot(labels, values, marker="o", linewidth=2.5, color="#1976d2")
                        ax1.set_ylim(0, 1)
                        ax1.set_ylabel("Top-1 Score")
                        ax1.set_title("Fusion Stage Graph")
                        ax1.grid(alpha=0.2)

                        if breed_labels and breed_values:
                            ax2.bar(breed_labels, breed_values, color=["#42a5f5", "#66bb6a", "#ffa726"])
                            ax2.set_ylim(0, 1)
                            ax2.set_ylabel("Confidence")
                            ax2.set_title("Top Breed Probabilities")
                            ax2.grid(axis="y", alpha=0.2)
                            for i, value in enumerate(breed_values):
                                ax2.text(i, min(value + 0.03, 0.98), f"{value * 100:.1f}%", ha="center", fontsize=9)
                        else:
                            ax2.axis("off")

                        if any(v > 0 for v in acc_values):
                            ax3.bar(acc_labels, acc_values, color=["#90caf9", "#80cbc4", "#a5d6a7", "#4caf50"])
                            ax3.set_ylim(0, 1)
                            ax3.set_ylabel("Estimated Accuracy")
                            ax3.set_title("Accuracy Fusion Graph")
                            ax3.grid(axis="y", alpha=0.2)
                        else:
                            ax3.bar(["TOP-1", "TOP-2", "TOP-3"], values[:3], color=["#b39ddb", "#80deea", "#c5e1a5"])
                            ax3.set_ylim(0, 1)
                            ax3.set_ylabel("Confidence Proxy")
                            ax3.set_title("Accuracy Proxy Graph")
                            ax3.grid(axis="y", alpha=0.2)

                        with tab1:
                            st.pyplot(fig, clear_figure=True, use_container_width=True)
                            st.caption("Fusion stages, prediction confidence, and reliability indicators shown together.")
                        with tab2:
                            with st.expander("Open raw backend response"):
                                st.json(result)
                        st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.error("Unknown response from backend.")
                    st.json(result)
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to backend server. Run `python app/server.py` first.")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")

if camera_image is not None and run_camera_predict:
    with st.spinner("Running prediction for camera capture..."):
        try:
            camera_bytes = camera_image.getvalue()
            response, latency_ms = _predict_from_bytes(camera_bytes, "camera_capture.png", "image/png")
            if response.status_code != 200:
                st.error(f"Server error ({response.status_code})")
                st.text(response.text)
            else:
                result = response.json()
                _add_history_entry("camera_capture.png", result)
                pred_type = result.get("prediction_type")
                preds = result.get("predictions", [])
                top = preds[0] if preds else {}
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.subheader("Camera Prediction")
                st.metric("Prediction Type", pred_type or "Unknown")
                st.metric("Top Breed", top.get("breed", "N/A"))
                st.metric("Latency", f"{latency_ms} ms")
                if top:
                    st.success(f"Best Match: {top.get('breed', 'N/A')} ({top.get('confidence', 'N/A')})")
                if pred_type == "Invalid Image":
                    st.warning(result.get("message", "Camera image rejected by gatekeeper."))
                elif pred_type == "Low Confidence":
                    st.warning(result.get("message", "Low confidence result."))
                st.markdown("</div>", unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Camera prediction failed: {exc}")

if run_batch and batch_files:
    batch_rows = []
    with st.spinner(f"Running batch prediction for {len(batch_files)} image(s)..."):
        for item in batch_files:
            try:
                img = Image.open(item)
                buff = io.BytesIO()
                img.save(buff, format="PNG")
                response, latency_ms = _predict_from_bytes(buff.getvalue(), item.name, item.type)
                if response.status_code != 200:
                    batch_rows.append(
                        {
                            "File": item.name,
                            "Status": f"Error {response.status_code}",
                            "Top Breed": "N/A",
                            "Confidence": "N/A",
                            "Latency (ms)": latency_ms,
                        }
                    )
                    continue

                result = response.json()
                _add_history_entry(item.name, result)
                preds = result.get("predictions", [])
                top = preds[0] if preds else {}
                quality = _get_image_quality_metrics(img)
                batch_rows.append(
                    {
                        "File": item.name,
                        "Status": result.get("prediction_type", "Unknown"),
                        "Top Breed": top.get("breed", "N/A"),
                        "Confidence": top.get("confidence", "N/A"),
                        "Quality Score": f"{quality['score'] * 100:.1f}%",
                        "Latency (ms)": latency_ms,
                    }
                )
            except Exception as exc:
                batch_rows.append(
                    {
                        "File": item.name,
                        "Status": "Processing Error",
                        "Top Breed": "N/A",
                        "Confidence": str(exc),
                        "Quality Score": "N/A",
                        "Latency (ms)": "N/A",
                    }
                )
    st.session_state.batch_results = batch_rows

if st.session_state.batch_results:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Batch Results")
    st.dataframe(st.session_state.batch_results, use_container_width=True)
    success_rows = [row for row in st.session_state.batch_results if row["Status"] in ("Breed", "Low Confidence")]
    if success_rows:
        breeds = {}
        for row in success_rows:
            breed_name = row.get("Top Breed", "N/A")
            breeds[breed_name] = breeds.get(breed_name, 0) + 1
        fig_batch, ax_batch = plt.subplots(figsize=(8, 3.5))
        ax_batch.bar(breeds.keys(), breeds.values(), color="#3f8fdc")
        ax_batch.set_title("Batch Top-Breed Distribution")
        ax_batch.set_ylabel("Count")
        ax_batch.grid(axis="y", alpha=0.2)
        st.pyplot(fig_batch, clear_figure=True, use_container_width=True)

        # Status vs breed heat-style matrix for stronger batch comparison.
        status_order = ["Breed", "Low Confidence", "Invalid Image", "Processing Error"]
        breed_labels = sorted(set(row.get("Top Breed", "N/A") for row in st.session_state.batch_results))
        matrix = np.zeros((len(status_order), max(len(breed_labels), 1)))
        label_to_idx = {label: idx for idx, label in enumerate(breed_labels)}
        for row in st.session_state.batch_results:
            status = row.get("Status", "Unknown")
            breed = row.get("Top Breed", "N/A")
            if status in status_order and breed in label_to_idx:
                matrix[status_order.index(status), label_to_idx[breed]] += 1
        if breed_labels:
            fig_matrix, ax_matrix = plt.subplots(figsize=(8.5, 3.8))
            im = ax_matrix.imshow(matrix, cmap="Blues", aspect="auto")
            ax_matrix.set_xticks(np.arange(len(breed_labels)))
            ax_matrix.set_xticklabels(breed_labels, rotation=30, ha="right")
            ax_matrix.set_yticks(np.arange(len(status_order)))
            ax_matrix.set_yticklabels(status_order)
            ax_matrix.set_title("Batch Comparison: Status vs Top Breed")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax_matrix.text(j, i, int(matrix[i, j]), ha="center", va="center", color="#0f2a43", fontsize=9)
            plt.colorbar(im, ax=ax_matrix, fraction=0.03, pad=0.02)
            st.pyplot(fig_matrix, clear_figure=True, use_container_width=True)

        # Best sample selector using confidence + quality combined score.
        scored_rows = []
        for row in success_rows:
            conf_val = _parse_confidence_percent(row.get("Confidence", "0"))
            q_val = _parse_confidence_percent(row.get("Quality Score", "0"))
            combined = 0.7 * conf_val + 0.3 * q_val
            scored_rows.append((combined, row))
        if scored_rows:
            best_score, best_row = sorted(scored_rows, key=lambda x: x[0], reverse=True)[0]
            st.markdown("#### Best Sample (Auto-Selected)")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("File", best_row.get("File", "N/A"))
            c2.metric("Top Breed", best_row.get("Top Breed", "N/A"))
            c3.metric("Confidence", best_row.get("Confidence", "N/A"))
            c4.metric("Combined Score", f"{best_score:.1f}")
    st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is None:
    st.info("Upload an image and click Analyze Breed to start.")

st.markdown("### Prediction History")
if st.session_state.history:
    history_tab1, history_tab2, history_tab3 = st.tabs(["Recent Predictions", "History Analytics", "Model Info"])
    with history_tab1:
        query = st.text_input("Search history by file/breed/type", placeholder="e.g., cattle, image_01, low confidence")
        for item in reversed(st.session_state.history):
            searchable_text = f"{item['file']} {item['top_breed']} {item['prediction_type']}".lower()
            if query and query.lower() not in searchable_text:
                continue
            st.markdown(
                f"**{item['timestamp']}** | `{item['file']}` | "
                f"{item['prediction_type']} | {item['top_breed']} ({item['top_confidence']})"
            )
    with history_tab2:
        breed_count = {}
        for item in st.session_state.history:
            breed = item["top_breed"]
            breed_count[breed] = breed_count.get(breed, 0) + 1
        if breed_count:
            fig_hist, ax_hist = plt.subplots(figsize=(7, 3.5))
            ax_hist.bar(breed_count.keys(), breed_count.values(), color="#1f7acb")
            ax_hist.set_title("Top Breed Frequency (Current Session)")
            ax_hist.set_ylabel("Count")
            ax_hist.grid(axis="y", alpha=0.2)
            st.pyplot(fig_hist, clear_figure=True, use_container_width=True)
        confidence_values = []
        for item in st.session_state.history:
            conf_text = str(item.get("top_confidence", "0")).replace("%", "").strip()
            try:
                confidence_values.append(float(conf_text))
            except ValueError:
                pass
        if confidence_values:
            st.metric("Average Top Confidence", f"{(sum(confidence_values) / len(confidence_values)):.2f}%")
    with history_tab3:
        st.markdown("#### Runtime Model Settings")
        st.markdown("- Gatekeeper threshold: `0.60`")
        st.markdown("- Breed minimum confidence: `0.35`")
        st.markdown("- Fusion weights: `ARR=0.60`, `Transformer=0.40`")
        st.caption("These are the active backend settings used by the inference logic.")

    report_pdf = _build_pdf_report(st.session_state.history)
    st.download_button(
        "Download Full Report (PDF)",
        data=report_pdf,
        file_name=f"livestock_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    if st.button("Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()
else:
    st.caption("No predictions yet in this session.")

st.sidebar.header("Presentation Mode")
st.sidebar.markdown(
    """
    This upgraded app now includes:
    - Premium dashboard-style UI
    - Real-time backend status
    - PDF report with records and graphs
    - Session history and analytics
    - Better visual storytelling for demos
    """
)