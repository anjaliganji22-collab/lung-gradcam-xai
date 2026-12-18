import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Explainable AI for Lung CT Analysis",
    page_icon="🫁",
    layout="wide",
)

# Clean blue-and-white styling
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #0b4f8a 0%, #1976d2 100%);
            color: #ffffff;
            padding: 18px 24px;
            border-radius: 10px;
            margin-bottom: 14px;
        }
        .main-header h1 {
            color: #ffffff;
            margin: 0;
            font-size: 1.75rem;
        }
        .main-header p {
            color: #e3f2fd;
            margin: 4px 0 0 0;
            font-size: 0.95rem;
        }
        .disclaimer-box {
            background-color: #eef6ff;
            border-left: 5px solid #1976d2;
            padding: 10px 14px;
            border-radius: 6px;
            color: #0b3966;
            margin-bottom: 18px;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "role" not in st.session_state:
    st.session_state.role = "Clinician"
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.markdown("### 🩺 Clinician Access")
    if not st.session_state.authenticated:
        username = st.text_input("Clinician ID / Email", placeholder="doctor@hospital.org")
        password = st.text_input("Passcode", type="password", placeholder="••••••")
        role = st.selectbox("Role", ["Clinician", "Radiologist", "Researcher"])
        if st.button("Sign In", type="primary", use_container_width=True):
            if username.strip() and password.strip():
                st.session_state.authenticated = True
                st.session_state.role = role
                st.success(f"Signed in as {role}")
            else:
                st.warning("Enter a clinician ID and passcode to continue.")
    else:
        st.success(f"Active Role: {st.session_state.role}")
        if st.button("Sign Out", use_container_width=True):
            st.session_state.authenticated = False
            st.rerun()

    st.divider()
    st.markdown("### ⚙️ Model & XAI Settings")
    selected_model = st.selectbox("CNN Backbone", ["ResNet50", "EfficientNet"])
    xai_methods = st.multiselect(
        "XAI Visualisation Methods",
        ["Grad-CAM", "Grad-CAM++", "Score-CAM / LIME"],
        default=["Grad-CAM", "Grad-CAM++", "Score-CAM / LIME"],
    )

st.markdown(
    """
    <div class="main-header">
        <h1>Explainable AI for Lung Cancer Detection (Grad-CAM)</h1>
        <p>CNN Lung CT Analysis, Multi-Method XAI Heatmaps, Clinical Risk Context &amp; Reporting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Research &amp; Educational Notice:</strong> This prototype is for academic research and
        visual explainability exploration only—not a standalone medical diagnostic device.
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Risk Intake & CT Analysis",
    "2. Batch & Multi-Slice View",
    "3. ResNet50 vs. EfficientNet",
    "4. History, Q&A & PDF Export",
])

with tab1:
    st.subheader("Pre-Scan Patient Risk Calculator")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        patient_name = st.text_input("Patient Name", value="Sample Patient")
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=52)
    with col2:
        smoking_status = st.selectbox("Smoking Status", ["No", "Yes"])
    with col3:
        smoking_years = st.number_input("Years of Smoking", min_value=0, max_value=80, value=0)
    with col4:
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
        risk_level = "High"
    elif risk_points >= 2:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    st.info(f"Baseline Clinical Risk Score: **{risk_level}** (Points: {risk_points})")

    st.subheader("Single CT Image / DICOM Upload")
    uploaded_scan = st.file_uploader(
        "Upload a CT scan (JPG, PNG, or DCM)",
        type=["jpg", "jpeg", "png", "dcm"],
    )
    st.caption(
        f"Selected Model: **{selected_model}** | Active XAI Methods: **{', '.join(xai_methods) if xai_methods else 'None'}** — "
        "Trained CNN inference and heatmap overlays will connect here in Steps 2 & 3."
    )

with tab2:
    st.subheader("Batch CT Screening (5–10 Scans) & Multi-Slice Viewer")
    batch_files = st.file_uploader(
        "Upload 5–10 CT images or DICOM slices",
        type=["jpg", "jpeg", "png", "dcm"],
        accept_multiple_files=True,
    )
    if batch_files:
        st.write(f"Queued files: **{len(batch_files)}**")
        slice_idx = st.slider("Slice / Scan Selector", 1, len(batch_files), 1)
        st.write(f"Inspecting item #{slice_idx}: `{batch_files[slice_idx - 1].name}`")

with tab3:
    st.subheader("CNN Architecture Comparison (ResNet50 vs. EfficientNet)")
    bench_df = pd.DataFrame({
        "Model": ["ResNet50", "EfficientNet"],
        "Validation Accuracy (%)": ["Pending Training", "Pending Training"],
        "Sensitivity": ["Pending Training", "Pending Training"],
        "Avg. Inference Time (ms)": ["Pending Training", "Pending Training"],
    })
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Doctor Dashboard History, Multilingual Q&A & PDF Report")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)
    else:
        st.write("No scan records logged in this session yet.")

    st.markdown("#### Multilingual Explanation Assistant (English / Kannada / Hindi)")
    lang = st.selectbox("Language", ["English", "Kannada", "Hindi"])
    question = st.text_input(
        "Ask about terms, confidence scores, or XAI heatmaps",
        placeholder="e.g., What does Adenocarcinoma mean?",
    )
    if question:
        st.write(
            f"**[{lang}]** Grad-CAM and related heatmaps highlight regions that strongly influenced "
            "the CNN score in this research prototype—they help inspect model focus and are not a "
            "standalone medical diagnosis."
        )

    st.markdown("#### PDF Clinical Summary Export")
    st.button("Generate & Download PDF Report (Connected in Step 6)", disabled=True)
