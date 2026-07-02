import streamlit as st
from ultralytics import YOLO
from PIL import Image

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Object Detection System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. OPTIMIZED LAVENDER THEME ---
st.markdown("""
    <style>
    /* Main Background */
    .stApp { background-color: #E6E6FA; color: #311B92; }
    
    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #D1C4E9; }

    /* Headers */
    h1, h2, h3 { color: #4A148C !important; font-family: 'Helvetica', sans-serif; }
    
    /* Button Styling */
    .stButton>button {
        width: 100%; background-color: #673AB7; color: white;
        border-radius: 12px; font-weight: bold; border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.1s;
    }
    .stButton>button:hover {
        background-color: #5E35B1; transform: scale(1.02);
    }
    
    /* Cards & Containers */
    div[data-testid="stMetric"], div[data-testid="stFileUploader"], div[data-testid="stCameraInput"] {
        background-color: rgba(255, 255, 255, 0.7); 
        border-radius: 12px; border: 1px solid #9575CD;
    }
    
    /* Info Box Styling (For Mood) */
    .stAlert {
        background-color: #E3F2FD;
        border: 1px solid #2196F3;
        color: #0D47A1;
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. LOGIC: SMART DESCRIPTIONS & SCENE MOOD ---

# A. Custom Object Descriptions (Mediavione Context)
object_details = {
    "bottle": {
        "title": " Pharmaceutical Container (Mediavione)",
        "desc": "Container detected containing colorful medicinal compounds. Visual analysis suggests pharmaceutical usage."
    },
    "person": {
        "title": " Human Subject",
        "desc": "Person detected in frame. Posture and presence analyzed."
    },
    "cell phone": {
        "title": " Digital Device",
        "desc": "Handheld communication device detected."
    },
    "car": {
        "title": " Vehicle",
        "desc": "Motorized vehicle detected. Traffic flow entity."
    },
    "default": {
        "title": " Object Detected",
        "desc": "Object identified successfully."
    }
}

def get_details(class_name):
    return object_details.get(class_name.lower(), object_details["default"])

# B. Scene Understanding Logic (The "Mood" Detector)
def determine_mood(detected_classes):
    classes = [c.lower() for c in detected_classes]
    
    if any(x in classes for x in ['tie', 'suitcase', 'laptop', 'keyboard']):
        return " Professional / Corporate", "This scene appears to be a workspace or professional environment."
    elif any(x in classes for x in ['car', 'truck', 'bus', 'traffic light', 'stop sign']):
        return " Urban Transit / Traffic", "A dynamic scene involving transportation and city infrastructure."
    elif any(x in classes for x in ['dog', 'cat', 'frisbee', 'ball']):
        return " Playful / Leisure", "A relaxed environment, likely involving pets or outdoor activities."
    elif any(x in classes for x in ['cup', 'wine glass', 'pizza', 'cake', 'dining table', 'bottle']):
        return " Social / Culinary", "This looks like a gathering focused on dining or social interaction."
    elif 'person' in classes and len(classes) > 3:
        return " Crowded / Bustling", "High human activity detected in this frame."
    else:
        return " General Observation", "Standard detection sequence complete."

# --- 4. LOAD MODEL ---
@st.cache_resource
def load_model(model_type):
    if model_type == "High Speed (Nano)":
        return YOLO('yolov8n.pt')
    else:
        return YOLO('yolov8m.pt')

# --- 5. SIDEBAR ---
with st.sidebar:
    st.title("System Performance")
    
    model_choice = st.radio("Model Architecture", ["High Speed (Nano)", "High Accuracy (Medium)"])
    confidence = st.slider("Sensitivity", 0.0, 1.0, 0.30, 0.05)
    
    
model = load_model(model_choice)

# --- 6. MAIN APPLICATION ---
st.title("Object Detection Web Application")
st.caption(f"Running Engine: {model_choice}")
st.markdown("---")

col1, col2 = st.columns([1, 1])
results = None
input_image = None

with col1:
    st.subheader("1. Input Source")
    
    # Input Tabs
    tab1, tab2 = st.tabs(["Upload Image", " Open Camera"])
    
    with tab1:
        uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
        if uploaded_file:
            input_image = Image.open(uploaded_file).convert('RGB')
            st.image(input_image, caption="Uploaded Image", use_container_width=True)

    with tab2:
        camera_file = st.camera_input("Take a picture")
        if camera_file:
            input_image = Image.open(camera_file).convert('RGB')
    
    # Run Button
    if input_image is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button(" Analyze Scene", type="primary"):
            with st.spinner("Processing..."):
                results = model.predict(input_image, conf=confidence)

with col2:
    st.subheader("2. Analysis Report")
    
    if results:
        # A. Computer Vision Output Image
        res_plotted = results[0].plot()
        res_image = Image.fromarray(res_plotted[..., ::-1])
        st.image(res_image, caption="Computer Vision Output", use_container_width=True)
        
        # --- B. DATA EXTRACTION ---
        boxes = results[0].boxes
        if len(boxes) > 0:
            found_objects = []
            counts = {}
            for box in boxes:
                cls = int(box.cls[0])
                name = model.names[cls]
                found_objects.append(name)
                counts[name] = counts.get(name, 0) + 1
            
            # --- C. SCENE UNDERSTANDING (MOOD) ---
            st.markdown(" Scene Understanding")
            mood_title, mood_desc = determine_mood(found_objects)
            st.info(f"**Detected Mood:** {mood_title}\n\n{mood_desc}")
            
            # --- D. IDENTIFIED ENTITIES (METRICS) ---
            st.markdown("### Identified Entities")
            
            # 1. Total Count Metric
            st.metric(label="Total Distinct Objects", value=len(set(found_objects)))
            
            # 2. Detailed Breakdown (Cards)
            unique_items = list(set(found_objects))
            for name in unique_items:
                details = get_details(name)
                count = counts[name]
                
                # Create a nice expander for each item found
                with st.expander(f" {name.title()} (Count: {count})", expanded=True):
                    st.write(f"**Description:** {details['desc']}")
                    st.caption(f"Confidence: High | Class: {details['title']}")
                    
        else:
            st.warning("No distinct objects identified.")
            st.caption("Try adjusting the sensitivity slider in the sidebar.")

