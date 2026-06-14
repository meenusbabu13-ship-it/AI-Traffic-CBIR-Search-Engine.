import os
import sys

import cv2
import chromadb
from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction
from ultralytics import YOLO


TRAFFIC_CLASSES = [0, 2, 3, 5, 7]


def crop_largest_traffic_object(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None, None

    model = YOLO("yolo11n.pt")
    results = model(image_path, verbose=False)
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
        return image, "full image - no traffic object detected"

    x1, y1, x2, y2, label = best_box
    return image[y1:y2, x1:x2], label


# 1. CONNECT TO YOUR EXISTING DATABASE
print("Connecting to your ChromaDB storage...")
client = chromadb.PersistentClient(path="chroma_storage")
embedding_function = OpenCLIPEmbeddingFunction()

collection = client.get_collection(
    name="traffic_search_collection",
    embedding_function=embedding_function
)
print("Database connected successfully!")

# 2. DEFINE THE QUERY IMAGE
cropped_folder = "cropped_objects"
all_crops = [f for f in os.listdir(cropped_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

if len(sys.argv) > 1:
    test_image_path = sys.argv[1]
else:
    test_filename = all_crops[0]
    test_image_path = os.path.join(cropped_folder, test_filename)

print(f"\nReading test image: {test_image_path}")
query_image_matrix, detected_label = crop_largest_traffic_object(test_image_path)

if query_image_matrix is None:
    print(f"Error: Could not read image at {test_image_path}")
    exit()

print(f"Query object used for search: {detected_label}")

# 3. RUN THE SEARCH QUERY NATIVELY WITH NUMPY ARRAY
print("Querying ChromaDB using the image pixel array...")
results = collection.query(
    query_images=[query_image_matrix],
    n_results=5
)

# 4. PRINT THE MATCH RESULTS
print("\n--- SEARCH RESULTS ---")
if not results or not results["ids"] or len(results["ids"][0]) == 0:
    print("ChromaDB returned 0 matching results.")
else:
    print("Based on your query, here are the top 5 most similar images found:\n")
    for i in range(len(results["ids"][0])):
        match_id = results["ids"][0][i]
        distance = results["distances"][0][i]
        metadata = results["metadatas"][0][i]

        print(f"Match #{i + 1}:")
        print(f"   - Database ID: {match_id}")
        print(f"   - File Name: {metadata['filename']}")
        print(f"   - Math Distance: {distance:.4f} (Lower means a closer match!)")
        print("-" * 40)
