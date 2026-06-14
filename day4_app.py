import os
import cv2
import numpy as np
import chromadb
from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction
import streamlit as st
from PIL import Image
from ultralytics import YOLO

TRAFFIC_CLASSES = [0, 2, 3, 5, 7]

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="AI Traffic Image Search Engine", layout="wide")

st.title("🎯 Multimodal AI Traffic Search Engine")
st.write("Upload a brand new image or select a cropped traffic object to find its top 5 most mathematically similar matches.")
st.markdown("---")

# --- 1. CONNECT TO DATABASE ---
@st.cache_resource
def load_database():
    client = chromadb.PersistentClient(path="chroma_storage")
    embedding_function = OpenCLIPEmbeddingFunction()
    collection = client.get_collection(
        name="traffic_search_collection",
        embedding_function=embedding_function
    )
    return collection


@st.cache_resource
def load_yolo_model():
    return YOLO("yolo11n.pt")


def crop_largest_traffic_object(image_bgr):
    if image_bgr is None:
        return None, "invalid image"

    model = load_yolo_model()
    results = model(image_bgr, verbose=False)
    best_box = None
    best_area = 0

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            if class_id not in TRAFFIC_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            area = max(0, x2 - x1) * max(0, y2 - y1)

            if area > best_area:
                best_area = area
                best_box = (x1, y1, x2, y2, model.names[class_id])

    if best_box is None:
        return image_bgr, "full image - no traffic object detected"

    x1, y1, x2, y2, label = best_box
    return image_bgr[y1:y2, x1:x2], label

try:
    collection = load_database()
    st.sidebar.success("✅ Connected to ChromaDB!")
except Exception as e:
    st.sidebar.error(f"❌ Connection Error: {e}")
    st.stop()

# --- 2. MULTI-INPUT SETTINGS (SIDEBAR) ---
st.sidebar.header("🔍 Search Settings")

# Option A: Real System Upload Box
uploaded_file = st.sidebar.file_uploader("Option 1: Upload a new image from system", type=["jpg", "jpeg", "png"])

# Option B: Fallback Dropdown List
cropped_folder = "cropped_objects"
all_crops = sorted([f for f in os.listdir(cropped_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

selected_filename = st.sidebar.selectbox(
    "Option 2: Or select an indexed database image:",
    ["-- Select an image --"] + all_crops,
)

# --- 3. DETERMINE AND LOAD THE QUERY IMAGE ---
query_img_bgr = None
display_name = ""
query_note = ""

if uploaded_file is not None:
    # Convert uploaded file to OpenCV compatible format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    uploaded_img_bgr = cv2.imdecode(file_bytes, 1)
    query_img_bgr, query_note = crop_largest_traffic_object(uploaded_img_bgr)
    display_name = uploaded_file.name
elif selected_filename != "-- Select an image --":
    # Use the dropdown selection if no file was uploaded
    query_image_path = os.path.join(cropped_folder, selected_filename)
    query_img_bgr = cv2.imread(query_image_path)
    display_name = selected_filename
    query_note = "indexed crop"
else:
    st.info("Upload an image or select an indexed database image to start searching.")
    st.stop()

# --- 4. DISPLAY ARCHITECTURE COLUMNS ---
col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("Your Input Query")
    if query_img_bgr is not None:
        query_img_rgb = cv2.cvtColor(query_img_bgr, cv2.COLOR_BGR2RGB)
        st.image(query_img_rgb, caption=display_name, use_container_width=True)
        st.caption(f"Search input: {query_note}")
    else:
        st.error("Failed to load query image.")
        st.stop()

# --- 5. RUN THE SEARCH QUERY & SHOW MATCHES ---
with col2:
    st.subheader("Top 5 Visual Lookalikes Found")
    
    # Run query using the selected image matrix array
    results = collection.query(
        query_images=[query_img_bgr],
        n_results=5
    )
    
    match_cols = st.columns(5)
    
    if results and results['ids'] and len(results['ids'][0]) > 0:
        for i in range(len(results['ids'][0])):
            match_id = results['ids'][0][i]
            distance = results['distances'][0][i]
            metadata = results['metadatas'][0][i]
            
            match_filename = metadata['filename']
            match_path = metadata['path']
            
            # Load and fix coloring of result image
            matched_img = cv2.imread(match_path)
            if matched_img is not None:
                matched_img_rgb = cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB)
                
                with match_cols[i]:
                    st.image(matched_img_rgb, caption=f"Match #{i+1}", use_container_width=True)
                    st.caption(f"**File:** {match_filename}")
                    st.caption(f"**Distance:** {distance:.4f}")
    else:
        st.warning("No matching items located in database.")
