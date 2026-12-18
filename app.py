import io
import time
import cv2
import numpy as np
import pandas as pd
import pydicom
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib.styles import getSampleStyleSheet

st.set_page_config(
    page_title="🫁Explainable AI for Lung CT Analysis using (GRAD-CAM)",
    page_icon="🫁",
    layout="wide",
)

DEFAULT_CLASSES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]

EVAL_TFMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "role" not in st.session_state:
    st.session_state.role = "Clinician"
if "history" not in st.session_state:
    st.session_state.history = []


def load_ct_image(uploaded_file):
    """Return a PIL RGB image and optional DICOM metadata summary."""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    meta = {"format": "Standard Image"}

    if name.endswith(".dcm"):
        ds = pydicom.dcmread(io.BytesIO(raw_bytes))
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        arr -= arr.min()
        if arr.max() > 0:
            arr = arr / arr.max() * 255.0
        rgb = np.stack([arr.astype(np.uint8)] * 3, axis=-1)
        pil_img = Image.fromarray(rgb, mode="RGB")
        meta = {
            "format": "DICOM (.dcm)",
            "Modality": str(getattr(ds, "Modality", "CT")),
            "Rows x Cols": f"{getattr(ds, 'Rows', '?')} x {getattr(ds, 'Columns', '?')}",
        }
        return pil_img, meta

    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return pil_img, meta


@st.cache_resource
def load_cnn_model(arch_name: str, num_classes: int = 4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = DEFAULT_CLASSES
    loaded_ckpt = False

    if arch_name == "EfficientNet":
        model = models.efficientnet_b0(weights=None)
        ckpt_path = "efficientnet_lung_ct.pth"
        if ckpt_path:
            try:
                ckpt = torch.load(ckpt_path, map_location=device)
                classes = ckpt.get("classes", DEFAULT_CLASSES)
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
                model.load_state_dict(ckpt["model_state"])
                loaded_ckpt = True
            except FileNotFoundError:
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
        target_layer = model.features[-1]
    else:
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        try:
            ckpt = torch.load("resnet50_lung_ct.pth", map_location=device)
            classes = ckpt.get("classes", DEFAULT_CLASSES)
            model.fc = nn.Linear(model.fc.in_features, len(classes))
            model.load_state_dict(ckpt["model_state"])
            loaded_ckpt = True
        except FileNotFoundError:
            pass
        target_layer = model.layer4[-1]

    model.to(device).eval()
    return model, target_layer, classes, device, loaded_ckpt


def run_prediction(model, device, classes, pil_img: Image.Image):
    tensor = EVAL_TFMS(pil_img).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(np.argmax(probs))
    return tensor, pred_idx, classes[pred_idx], float(probs[pred_idx] * 100.0), elapsed_ms, probs


def generate_xai_overlays(model, target_layer, tensor, pil_img: Image.Image, pred_idx: int, methods):
    resized = pil_img.resize((224, 224))
    rgb_float = np.float32(np.array(resized)) / 255.0
    targets = [ClassifierOutputTarget(pred_idx)]
    overlays = {}

    cam_map = {
        "Grad-CAM": GradCAM,
        "Grad-CAM++": GradCAMPlusPlus,
        "Score-CAM": ScoreCAM,
    }

    for method in methods:
        cam_cls = cam_map.get(method, GradCAM)
        try:
            with cam_cls(model=model, target_layers=[target_layer]) as cam:
                if method == "Score-CAM":
                    cam.batch_size = 16
                grayscale_cam = cam(input_tensor=tensor, targets=targets)[0, :]
                overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
                overlays[method] = Image.fromarray(overlay)
        except Exception as exc:
            st.warning(f"⚠️ Could not render {method}: {exc}")

    return overlays


def build_pdf_report(
    patient_name: str,
    age: int,
    risk_level: str,
    model_name: str,
    pred_label: str,
    confidence: float,
    doctor_note: str,
    ct_img: Image.Image,
    cam_img: Image.Image | None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Explainable AI Lung CT Clinical Summary (Research Prototype)", styles["Title"]),
        Spacer(1, 0.15 * inch),
        Paragraph(f"<b>Patient Name:</b> {patient_name} | <b>Age:</b> {age}", styles["Normal"]),
        Paragraph(f"<b>Baseline Clinical Risk:</b> {risk_level}", styles["Normal"]),
        Paragraph(
            f"<b>Model:</b> {model_name} | <b>Prediction:</b> {pred_label} ({confidence:.2f}%)",
            styles["Normal"],
        ),
        Spacer(1, 0.15 * inch),
        Paragraph(f"<b>Clinician Note / Suggestion:</b> {doctor_note or 'Review with radiologist.'}", styles["Normal"]),
        Spacer(1, 0.2 * inch),
    ]

    ct_buf = io.BytesIO()
    ct_img.resize((240, 240)).save(ct_buf, format="PNG")
    ct_buf.seek(0)
    story.append(Paragraph("<b>Input CT Scan:</b>", styles["Heading3"]))
    story.append(RLImage(ct_buf, width=2.4 * inch, height=2.4 * inch))

    if cam_img is not None:
        cam_buf = io.BytesIO()
        cam_img.resize((240, 240)).save(cam_buf, format="PNG")
        cam_buf.seek(0)
        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("<b>Explainability Heatmap Overlay:</b>", styles["Heading3"]))
        story.append(RLImage(cam_buf, width=2.4 * inch, height=2.4 * inch))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()


def answer_multilingual(lang: str, question: str, pred_label: str | None) -> str:
    context_label = pred_label or "lung CT findings"
    q = question.lower()
    if lang == "Kannada":
        return (
            f"ಈ ಶೈಕ್ಷಣಿಕ ಮಾದರಿಯಲ್ಲಿ '{context_label}' ಸಂಬಂಧಿಸಿದ ಹೀಟ್‌ಮ್ಯಾಪ್‌ಗಳು (Grad-CAM / Grad-CAM++ / Score-CAM) "
            f"ಚಿತ್ರದ ಯಾವ ಭಾಗಗಳು ಮಾದರಿಯ ಅಂಕಕ್ಕೆ ಹೆಚ್ಚು ಕೊಡುಗೆ ನೀಡಿವೆ ಎಂಬುದನ್ನು ತೋರಿಸುತ್ತವೆ. ಇದು ವೈದ್ಯಕೀಯ "
            f"ನಿರ್ಣಯವಲ್ಲ; ಅರ್ಹ ವೈದ್ಯರ/ರೇಡಿಯಾಲಜಿಸ್ಟ್ ಅವರ ಪರಿಶೀಲನೆ ಅಗತ್ಯ. (ಪ್ರಶ್ನೆ: {question})"
        )
    if lang == "Hindi":
        return (
            f"इस शैक्षणिक प्रोटोटाइप में '{context_label}' से जुड़े हीटमैप (Grad-CAM / Grad-CAM++ / Score-CAM) "
            f"दिखाते हैं कि सीटी इमेज के किस हिस्से ने मॉडल के स्कोर को प्रभावित किया। यह अंतिम चिकित्सीय "
            f"निदान नहीं है; डॉक्टर या रेडियोलॉजिस्ट की सलाह आवश्यक है। (प्रश्न: {question})"
        )
    detail = (
        "Adenocarcinoma, squamous cell carcinoma, and large cell carcinoma are lung cancer subtypes "
        "often studied in chest CT research alongside normal scans."
        if "adeno" in q or "carcinoma" in q or "subtype" in q
        else f"Heatmaps for {context_label} highlight regions influencing the CNN score and serve as an "
             "educational explanation aid rather than a standalone clinical diagnosis."
    )
    return f"{detail} (Question: {question})"


with st.sidebar:
    st.header("🩺 Clinician Access")
    if not st.session_state.authenticated:
        username = st.text_input("Clinician ID / Email", placeholder="doctor@hospital.org")
        password = st.text_input("Passcode", type="password", placeholder="••••••")
        role = st.selectbox("Role", ["Clinician", "Radiologist", "Researcher"])
        if st.button("🔐 Sign In", type="primary", use_container_width=True):
            if username.strip() and password.strip():
                st.session_state.authenticated = True
                st.session_state.role = role
                st.rerun()
            else:
                st.warning("⚠️ Enter a clinician ID and passcode to continue.")
    else:
        st.success(f"✅ Active Role: {st.session_state.role}")
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state.authenticated = False
            st.rerun()

    st.divider()
    st.header("⚙️ Model & XAI Settings")
    selected_model = st.selectbox("🧠 CNN Backbone", ["EfficientNet", "ResNet50"])
    xai_methods = st.multiselect(
        "🔥 XAI Visualisation Methods",
        ["Grad-CAM", "Grad-CAM++", "Score-CAM"],
        default=["Grad-CAM", "Grad-CAM++"],
    )

st.title("🫁 Explainable AI for Lung Cancer Detection Using Grad-CAM")
st.caption("CNN Lung CT Analysis, Multi-Method XAI Heatmaps, Clinical Risk Context & Reporting")

st.info(
    "ℹ️ **Research & Educational Notice:** This prototype is for academic research and visual "
    "explainability exploration only—not a standalone medical diagnostic device."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 1. Risk Intake & CT Analysis",
    "🗂️ 2. Batch & Multi-Slice View",
    "📊 3. ResNet50 vs. EfficientNet",
    "📁 4. History, Q&A & PDF Export",
])

with tab1:
    st.subheader("🩺 Pre-Scan Patient Risk Calculator")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        patient_name = st.text_input("Patient Name", value="Sample Patient")
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=52)
    with c2:
        smoking_status = st.selectbox("Smoking Status", ["No", "Yes"])
    with c3:
        smoking_years = st.number_input("Years of Smoking", min_value=0, max_value=80, value=0)
    with c4:
        family_history = st.selectbox("Family History of Lung Cancer", ["No", "Yes"])

    risk_points = 0
    if age >= 55:
        risk_points += 2
    elif age >= 40:
        risk_points += 1
    if smoking_status == "Yes":
        risk_points += 2 + (2 if smoking_years >= 15 else 1)
    if family_history == "Yes":
        risk_points += 2

    if risk_points >= 5:
        risk_level = "🔴 High"
    elif risk_points >= 2:
        risk_level = "🟡 Medium"
    else:
        risk_level = "🟢 Low"

    st.write(f"**Baseline Clinical Risk Score:** {risk_level} (Points: {risk_points})")

    st.divider()
    st.subheader("🩻 Single CT Image / DICOM Upload & XAI Heatmaps")
    uploaded_scan = st.file_uploader(
        "Upload a CT scan (JPG, PNG, or DCM)",
        type=["jpg", "jpeg", "png", "dcm"],
    )

    if uploaded_scan is not None:
        pil_img, meta = load_ct_image(uploaded_scan)
        model, target_layer, classes, device, loaded_ckpt = load_cnn_model(selected_model)
        tensor, pred_idx, pred_label, confidence, elapsed_ms, _ = run_prediction(
            model, device, classes, pil_img
        )

        status_note = (
            "✅ Loaded trained checkpoint"
            if loaded_ckpt
            else "⚠️ Checkpoint not found locally; using base weights"
        )
        st.caption(f"{status_note} | Input: {meta.get('format')} | Inference: {elapsed_ms:.1f} ms")

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", pred_label)
        m2.metric("Confidence", f"{confidence:.2f}%")
        m3.metric("Risk Score", risk_level)

        overlays = generate_xai_overlays(
            model, target_layer, tensor, pil_img, pred_idx, xai_methods
        ) if xai_methods else {}

        cols = st.columns(1 + len(overlays))
        cols[0].image(pil_img, caption="Original CT Scan", use_container_width=True)
        for idx, (m_name, ov_img) in enumerate(overlays.items(), start=1):
            cols[idx].image(ov_img, caption=f"{m_name} Overlay", use_container_width=True)

        doctor_note = st.text_input(
            "🩺 Clinician Observation / Suggestion",
            value="Correlate visual heatmap focus with clinical presentation and CT slice context.",
        )

        if st.button("💾 Log Scan to Doctor Dashboard History"):
            st.session_state.history.append({
                "Patient": patient_name,
                "Age": age,
                "Risk": risk_level,
                "Model": selected_model,
                "Prediction": pred_label,
                "Confidence (%)": round(confidence, 2),
                "Note": doctor_note,
            })
            st.success("✅ Saved record to session history.")

        first_overlay = next(iter(overlays.values()), None)
        pdf_bytes = build_pdf_report(
            patient_name, age, risk_level, selected_model,
            pred_label, confidence, doctor_note, pil_img, first_overlay,
        )
        st.download_button(
            "📥 Download PDF Clinical Summary",
            data=pdf_bytes,
            file_name=f"{patient_name.replace(' ', '_')}_lung_ct_report.pdf",
            mime="application/pdf",
        )

with tab2:
    st.subheader("🗂️ Batch CT Screening (5–10 Scans) & Multi-Slice Viewer")
    batch_files = st.file_uploader(
        "Upload 5–10 CT images or DICOM slices",
        type=["jpg", "jpeg", "png", "dcm"],
        accept_multiple_files=True,
    )
    if batch_files:
        model, _, classes, device, _ = load_cnn_model(selected_model)
        rows = []
        imgs = []
        for f in batch_files[:10]:
            im, _ = load_ct_image(f)
            _, _, label, conf, ms, _ = run_prediction(model, device, classes, im)
            imgs.append((f.name, im))
            rows.append({
                "File": f.name,
                "Model": selected_model,
                "Prediction": label,
                "Confidence (%)": round(conf, 2),
                "Time (ms)": round(ms, 1),
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if len(imgs) > 1:
            slice_idx = st.slider("🎞️ Slice / Scan Selector", 1, len(imgs), 1)
        else:
            slice_idx = 1
        st.image(imgs[slice_idx - 1][1], caption=f"Slice #{slice_idx}: {imgs[slice_idx - 1][0]}", width=360)
        st.image(imgs[slice_idx - 1][1], caption=f"Slice #{slice_idx}: {imgs[slice_idx - 1][0]}", width=360)

with tab3:
    st.subheader("📊 CNN Architecture Comparison (ResNet50 vs. EfficientNet)")
    bench_df = pd.DataFrame({
        "Model": ["ResNet50", "EfficientNet"],
        "Colab Test Accuracy (%)": ["80.32%", "84.76%"],
        "Val Accuracy (Epoch 5)": ["77.78%", "86.11%"],
        "Avg. Batch Time (ms)": ["80.52 ms", "35.02 ms"],
    })
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("📁 Doctor Dashboard History, Multilingual Q&A & PDF Report")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.write("🕒 No scan records logged in this session yet. Analyze a scan in Tab 1 and log it.")

    st.markdown("#### 🌐 Multilingual Explanation Assistant (English / Kannada / Hindi)")
    lang = st.selectbox("Language", ["English", "Kannada", "Hindi"])
    question = st.text_input(
        "Ask about terms, confidence scores, or XAI heatmaps",
        placeholder="e.g., What does Adenocarcinoma mean?",
    )
    if question:
        last_pred = st.session_state.history[-1]["Prediction"] if st.session_state.history else None
        st.write(f"💬 **[{lang}]** {answer_multilingual(lang, question, last_pred)}")
