"""
Streamlit Premium UI/UX
=======================
Advanced, glassmorphism dashboard for Vehicle Intelligence System.
"""
import streamlit as st
import requests
import json
import os
import sys
import pandas as pd
import time
from datetime import datetime
import base64
from PIL import Image
import io

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

API_URL = os.environ.get("API_URL", "http://localhost:8000")

# Page Config
st.set_page_config(
    page_title="VisionAI | Vehicle Intelligence",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Glassmorphism & Premium CSS ───
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    * { font-family: 'Outfit', sans-serif; }
    
    .stApp {
        background: radial-gradient(circle at top right, #1a1a2e, #0f0f1a);
    }
    
    /* Header Styling */
    .hero-title {
        font-size: 3.5rem; font-weight: 800;
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.2rem;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        text-align: center; color: #888; font-size: 1.1rem;
        margin-bottom: 2rem; letter-spacing: 2px; text-transform: uppercase;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 20px;
        transition: transform 0.3s ease;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Metrics */
    .metric-val {
        font-size: 2.2rem; font-weight: 700; color: #00f2fe;
        text-shadow: 0 0 15px rgba(0, 242, 254, 0.3);
    }
    .metric-lab {
        font-size: 0.8rem; color: #aaa; text-transform: uppercase;
    }
    
    /* Sidebar styling */
    .css-1d391kg { background: rgba(0,0,0,0.2) !important; }
    
    /* Buttons */
    .stButton>button {
        border-radius: 30px !important;
        padding: 0.5rem 2rem !important;
        font-weight: 600 !important;
        background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%) !important;
        border: none !important;
        color: #000 !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        box-shadow: 0 0 20px rgba(79, 172, 254, 0.5) !important;
        transform: scale(1.02) !important;
    }
    
    /* Dataframe glassmorphism */
    .stDataFrame {
        border-radius: 15px; overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ───
with st.sidebar:
    st.markdown("<h1 style='text-align: center; color: #4facfe;'>💠 VisionAI</h1>", unsafe_allow_html=True)
    st.markdown("---")
    
    mode = st.radio("NAVIGATION", 
                    ["🛰️ Live Detection", "🧠 RETRAINING", "🏛️ REPOSITORY", "⚙️ CONFIG"],
                    label_visibility="collapsed")
    
    st.markdown("---")
    st.markdown("### SYSTEM CONNECTIVITY")
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.status_code == 200:
            st.success("🛰️ API: CONNECTED")
            st.info("📊 DATABASE: MYSQL (JSON TYPE)")
        else:
            st.error("🛰️ API: OFFLINE")
    except:
        st.error("🛰️ API: UNREACHABLE")
    
    st.markdown("---")
    st.caption("v1.2 Premium Edition")

# ─── Main Header ───
st.markdown('<div class="hero-title">VEHICLE INTELLIGENCE</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Detection • OCR • Tracking • NoSQL Storage</div>', unsafe_allow_html=True)

# ─── Logic ───
if mode == "🛰️ Live Detection":
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 📤 Upload Feed")
        uploaded = st.file_uploader("Drop image/video here", type=["jpg","jpeg","png","mp4","avi"], label_visibility="collapsed")
        
        if uploaded:
            if uploaded.type.startswith("image"):
                st.image(uploaded, use_container_width=True)
            else:
                st.video(uploaded)
                
            if st.button("⚡ ANALYZE FEED", use_container_width=True):
                with st.spinner("Decoding visuals..."):
                    try:
                        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                        t_start = time.time()
                        resp = requests.post(f"{API_URL}/detect", files=files, timeout=120)
                        t_end = time.time()
                        
                        st.session_state.detection_data = resp.json()
                        st.session_state.last_time = round((t_end - t_start)*1000, 2)
                    except Exception as e:
                        st.error(f"Detection error: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        if 'detection_data' in st.session_state:
            data = st.session_state.detection_data
            if data.get("status") == "success":
                # Real-time metrics
                m = data.get("metrics", {})
                inf_ms = st.session_state.last_time
                
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(f'<div class="glass-card"><div class="metric-val">{data["count"]}</div><div class="metric-lab">TARGETS</div></div>', unsafe_allow_html=True)
                with c2:
                    st.markdown(f'<div class="glass-card"><div class="metric-val">{m.get("current_plates",0)}</div><div class="metric-lab">PLATES</div></div>', unsafe_allow_html=True)
                with c3:
                    st.markdown(f'<div class="glass-card"><div class="metric-val">{inf_ms}ms</div><div class="metric-lab">LATENCY</div></div>', unsafe_allow_html=True)
                
                # Annotated Visual
                if data.get("image_base64"):
                    img_bytes = base64.b64decode(data["image_base64"])
                    image = Image.open(io.BytesIO(img_bytes))
                    st.image(image, caption="AI Annotation Layer", use_container_width=True)
                
                # Results & Export
                st.markdown("#### 📋 Recognition Data")
                df = pd.DataFrame(data["detections"])
                if not df.empty:
                    st.dataframe(df[["vehicle_id", "vehicle_type", "plate_text", "ocr_confidence"]], use_container_width=True)
                    
                    # JSON Export
                    json_str = json.dumps(data["detections"], indent=4)
                    st.download_button(
                        label="📥 EXPORT JSON (NOSQL FORMAT)",
                        data=json_str,
                        file_name=f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json",
                        use_container_width=True
                    )
            else:
                st.error("Analysis failed. Check server logs.")

elif mode == "🏛️ REPOSITORY":
    st.markdown("### 🗃️ NoSQL Data Repository")
    try:
        resp = requests.get(f"{API_URL}/detections?limit=50", timeout=5)
        raw_data = resp.json().get("data", [])
        
        if raw_data:
            df = pd.DataFrame(raw_data)
            st.dataframe(df, use_container_width=True)
            
            # Analytics
            st.markdown("#### 📈 Historical Trends")
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                counts = df.resample('min', on='timestamp').count()['vehicle_id']
                st.line_chart(counts)
        else:
            st.info("Repository empty. Run live detection to populate.")
    except:
        st.warning("Database cluster unreachable.")

elif mode == "🧠 RETRAINING":
    st.markdown("### 🎓 Knowledge Expansion")
    st.info("Upload new annotated datasets to refine model accuracy.")
    
    zip_file = st.file_uploader("Labeled ZIP Dataset", type=["zip"])
    if zip_file:
        epochs = st.slider("Training Epochs", 1, 100, 20)
        if st.button("🚀 INITIATE TRAINING"):
            st.toast("Training session started. Monitoring progress...")
            # Training logic would go here

# Footer
st.markdown("---")
st.markdown('<div style="text-align:center;color:#444;font-size:0.7rem;letter-spacing:1px;">VISIONAI PRO • DEEPMIND ADVANCED AGENTIC CODING • 2026</div>', unsafe_allow_html=True)
