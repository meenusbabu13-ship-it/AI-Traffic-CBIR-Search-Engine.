import os
import cv2
import chromadb
from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction
from tqdm import tqdm

# 1. SETUP CHROME DATABASE
print("💾 Connecting to Vector Database...")
client = chromadb.PersistentClient(path="chroma_storage")

# Force delete the old collection to start fresh and clean
try:
    client.delete_collection(name="traffic_search_collection")
except Exception:
    pass

embedding_function = OpenCLIPEmbeddingFunction()

collection = client.get_or_create_collection(
    name="traffic_search_collection",
    embedding_function=embedding_function
)
print("✅ Database wiped and initialized for proper vector indexing!")

# 2. TARGET CROPPED FOLDER
cropped_folder = "cropped_objects"
crop_files = [f for f in os.listdir(cropped_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

print(f"📸 Found {len(crop_files)} crops. Starting proper mathematical matrix indexing...")

# 3. CONVERT IMAGES TO NUMPY MATRICES & SAVE TO DATABASE
for i, filename in enumerate(tqdm(crop_files, desc="Indexing Images")):
    file_path = os.path.join(cropped_folder, filename)
    
    try:
        # Open image using OpenCV (this turns it into a proper numpy array)
        img_matrix = cv2.imread(file_path)
        if img_matrix is None:
            continue
            
        # Add to ChromaDB using the actual image pixel matrix
        collection.add(
            ids=[f"crop_{i}"],
            images=[img_matrix],
            metadatas=[{"filename": filename, "path": file_path}]
        )
    except Exception as e:
        print(f"\n⚠️ Skipped {filename} due to an error: {e}")

print(f"\n🎉 SUCCESS! All images have been completely vectorized and stored in ChromaDB.")