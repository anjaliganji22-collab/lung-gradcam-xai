import io
import time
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
    page_title="🫁Explainable AI for Lung CT Analysis using(GRAD-CAM)",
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

DASHBOARDS = [
    "🩺 Clinician Dashboard",
    "🩻 Radiologist & Batch Dashboard",
    "🔬 Researcher & Multilingual Dashboard",
]

ROLE_DEFAULT_DASHBOARD = {
    "Clinician": "🩺 Clinician Dashboard",
    "Radiologist": "🩻 Radiologist & Batch Dashboard",
    "Researcher": "🔬 Researcher & Multilingual Dashboard",
}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_id" not in st.session_state:
    st.session_state.user_id = ""
if "role" not in st.session_state:
    st.session_state.role = "Clinician"
if "active_dashboard" not in st.session_state:
    st.session_state.active_dashboard = DASHBOARDS[0]
if "history" not in st.session_state:
    st.session_state.history = []


def load_ct_image(uploaded_file):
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
        meta = {"format": "DICOM (.dcm)"}
        return pil_img, meta

    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return pil_img, meta


@st.cache_resource
def load_cnn_model(arch_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = DEFAULT_CLASSES
    loaded_ckpt = False

    if arch_name == "EfficientNet":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
        try:
            ckpt = torch.load("efficientnet_lung_ct.pth", map_location=device)
            classes = ckpt.get("classes", DEFAULT_CLASSES)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
            model.load_state_dict(ckpt["model_state"])
            loaded_ckpt = True
        except FileNotFoundError:
            pass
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
    return tensor, pred_idx, classes[pred_idx], float(probs[pred_idx] * 100.0), elapsed_ms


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
        Paragraph("Explainable AI Lung CT Clinical Summary", styles["Title"]),
        Spacer(1, 0.15 * inch),
        Paragraph(f"<b>Patient Name:</b> {patient_name} | <b>Age:</b> {age}", styles["Normal"]),
        Paragraph(f"<b>Baseline Clinical Risk:</b> {risk_level}", styles["Normal"]),
        Paragraph(
            f"<b>Model:</b> {model_name} | <b>Prediction:</b> {pred_label} ({confidence:.2f}%)",
            styles["Normal"],
        ),
        Spacer(1, 0.15 * inch),
        Paragraph(f"<b>Clinician Note:</b> {doctor_note}", styles["Normal"]),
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
    if lang == "Kannada":
        return (
            f"'{context_label}' ಸಂಬಂಧಿಸಿದ ಹೀಟ್‌ಮ್ಯಾಪ್‌ಗಳು (Grad-CAM / Grad-CAM++ / Score-CAM) "
            f"ಚಿತ್ರದ ಯಾವ ಭಾಗಗಳು ಮಾದರಿಯ ಫಲಿತಾಂಶಕ್ಕೆ ಹೆಚ್ಚು ಕೊಡುಗೆ ನೀಡಿವೆ ಎಂಬುದನ್ನು ತೋರಿಸುತ್ತವೆ. "
            f"(ಪ್ರಶ್ನೆ: {question})"
        )
    if lang == "Hindi":
        return (
            f"'{context_label}' से जुड़े हीटमैप (Grad-CAM / Grad-CAM++ / Score-CAM) दिखाते हैं कि "
            f"सीटी इमेज के किस हिस्से ने मॉडल के स्कोर को प्रभावित किया। (प्रश्न: {question})"
        )
    return (
        f"For {context_label}, XAI heatmaps highlight spatial regions contributing to the CNN score "
        f"alongside clinical context. (Question: {question})"
    )


def render_login_page():
    st.title("🫁 Explainable AI for Lung Cancer Detection Using Grad-CAM")
    st.subheader("🔐 Login Portal")
    st.write("Sign in to access your workspace and switch between the **3 Dashboards**.")

    col1, col2, col3 = st.columns([1, 1.4, 1])
    with col2:
        with st.form("login_form"):
            user_id = st.text_input("User ID / Email", placeholder="e.g., dr.anjali@hospital.org")
            passcode = st.text_input("Password", type="password", placeholder="Enter password")
            role = st.selectbox("Select Primary Role", ["Clinician", "Radiologist", "Researcher"])
            submitted = st.form_submit_button("🚀 Login", type="primary", use_container_width=True)

            if submitted:
                if user_id.strip() and passcode.strip():
                    st.session_state.logged_in = True
                    st.session_state.user_id = user_id.strip()
                    st.session_state.role = role
                    st.session_state.active_dashboard = ROLE_DEFAULT_DASHBOARD[role]
                    st.rerun()
                else:
                    st.error("Please enter both User ID / Email and Password.")


if not st.session_state.logged_in:
    render_login_page()
    st.stop()

with st.sidebar:
    st.markdown(f"**User:** `{st.session_state.user_id}`")
    st.markdown(f"**Role:** `{st.session_state.role}`")
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

    st.divider()
    st.header("🧭 Select Dashboard")
    selected_dash = st.radio(
        "Switch between the 3 Dashboards",
        DASHBOARDS,
        index=DASHBOARDS.index(st.session_state.active_dashboard),
    )
    st.session_state.active_dashboard = selected_dash

    st.divider()
    st.header("⚙️ Model & XAI Settings")
    selected_model = st.selectbox("🧠 CNN Backbone", ["EfficientNet", "ResNet50"])
    xai_methods = st.multiselect(
        "🔥 XAI Visualisation Methods",
        ["Grad-CAM", "Grad-CAM++", "Score-CAM"],
        default=["Grad-CAM", "Grad-CAM++"],
    )

st.title("🫁 Explainable AI for Lung Cancer Detection Using Grad-CAM")
st.caption(f"Active Workspace: **{st.session_state.active_dashboard}**")

# Quick top switcher across all 3 dashboards as well
d1, d2, d3 = st.columns(3)
with d1:
    if st.button("🩺 1. Clinician Dashboard", use_container_width=True):
        st.session_state.active_dashboard = DASHBOARDS[0]
        st.rerun()
with d2:
    if st.button("🩻 2. Radiologist & Batch Dashboard", use_container_width=True):
        st.session_state.active_dashboard = DASHBOARDS[1]
        st.rerun()
with d3:
    if st.button("🔬 3. Researcher & Multilingual Dashboard", use_container_width=True):
        st.session_state.active_dashboard = DASHBOARDS[2]
        st.rerun()

st.divider()

if st.session_state.active_dashboard == DASHBOARDS[0]:
    st.subheader("🩺 Clinician Dashboard — Patient Risk Intake, Single CT & XAI Report")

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

    risk_level = "🔴 High" if risk_points >= 5 else ("🟡 Medium" if risk_points >= 2 else "🟢 Low")
    st.write(f"**Baseline Clinical Risk Score:** {risk_level} (Points: {risk_points})")

    uploaded_scan = st.file_uploader(
        "Upload a CT scan (JPG, PNG, or DCM)",
        type=["jpg", "jpeg", "png", "dcm"],
    )

    if uploaded_scan is not None:
        pil_img, meta = load_ct_image(uploaded_scan)
        model, target_layer, classes, device, loaded_ckpt = load_cnn_model(selected_model)
        tensor, pred_idx, pred_label, confidence, elapsed_ms = run_prediction(
            model, device, classes, pil_img
        )

        st.caption(
            f"{'✅ Checkpoint loaded' if loaded_ckpt else '⚠️ Base weights'} | "
            f"{meta.get('format')} | {elapsed_ms:.1f} ms"
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", pred_label)
        m2.metric("Confidence", f"{confidence:.2f}%")
        m3.metric("Risk Score", risk_level)

        overlays = (
            generate_xai_overlays(model, target_layer, tensor, pil_img, pred_idx, xai_methods)
            if xai_methods
            else {}
        )

        cols = st.columns(1 + len(overlays))
        cols[0].image(pil_img, caption="Original CT Scan", use_container_width=True)
        for idx, (m_name, ov_img) in enumerate(overlays.items(), start=1):
            cols[idx].image(ov_img, caption=f"{m_name} Overlay", use_container_width=True)

        doctor_note = st.text_input(
            "🩺 Clinician Note",
            value="Correlate heatmap focus with clinical presentation and CT slice context.",
        )

        if st.button("💾 Log Scan to History"):
            st.session_state.history.append({
                "Patient": patient_name,
                "Age": age,
                "Risk": risk_level,
                "Model": selected_model,
                "Prediction": pred_label,
                "Confidence (%)": round(confidence, 2),
                "Note": doctor_note,
            })
            st.success("✅ Logged to session history.")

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

elif st.session_state.active_dashboard == DASHBOARDS[1]:
    st.subheader("🩻 Radiologist & Batch Dashboard — Multi-Scan Screening & Slice Viewer")

    batch_files = st.file_uploader(
        "Upload 1–10 CT images or DICOM slices",
        type=["jpg", "jpeg", "png", "dcm"],
        accept_multiple_files=True,
    )
    if batch_files:
        model, _, classes, device, _ = load_cnn_model(selected_model)
        rows = []
        imgs = []
        for f in batch_files[:10]:
            im, _ = load_ct_image(f)
            _, _, label, conf, ms = run_prediction(model, device, classes, im)
            imgs.append((f.name, im))
            rows.append({
                "File": f.name,
                "Model": selected_model,
                "Prediction": label,
                "Confidence (%)": round(conf, 2),
                "Time (ms)": round(ms, 1),
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        slice_idx = st.slider("🎞️ Slice / Scan Selector", 1, len(imgs), 1) if len(imgs) > 1 else 1
        st.image(imgs[slice_idx - 1][1], caption=f"Slice #{slice_idx}: {imgs[slice_idx - 1][0]}", width=360)

else:
    st.subheader("🔬 Researcher & Multilingual Dashboard — Benchmarks, History & Q&A")

    bench_df = pd.DataFrame({
        "Model": ["ResNet50", "EfficientNet"],
        "Test Accuracy (%)": ["80.32%", "84.76%"],
        "Val Accuracy (Epoch 5)": ["77.78%", "86.11%"],
        "Avg. Batch Time (ms)": ["80.52 ms", "35.02 ms"],
    })
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    st.markdown("#### 📁 Session Scan History")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.write("No scans logged in this session yet.")

    st.markdown("#### 🌐 Multilingual Q&A (English / Kannada / Hindi)")
    lang = st.selectbox("Language", ["English", "Kannada", "Hindi"])
    question = st.text_input("Ask a question", placeholder="e.g., How do Grad-CAM heatmaps work?")
    if question:
        last_pred = st.session_state.history[-1]["Prediction"] if st.session_state.history else None
        st.write(f"💬 **[{lang}]** {answer_multilingual(lang, question, last_pred)}")
