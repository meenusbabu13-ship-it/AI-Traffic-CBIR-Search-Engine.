import os
import cv2
from ultralytics import YOLO

# 1. SETUP DIRECTORIES
input_folder = "traffic_dataset"
output_folder = "cropped_objects"

# Create the cropped_objects folder automatically if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"📁 Created '{output_folder}' folder automatically!")

# 2. LOAD YOLO11
print("⏳ Loading YOLO11...")
model = YOLO("yolo11n.pt")  # Downloads a small, fast 11MB brain on the first run
print("✅ YOLO11 loaded!")

# 3. CHOOSE TRAFFIC OBJECTS (0=person, 2=car, 3=motorcycle, 5=bus, 7=truck)
TRAFFIC_CLASSES = [0, 2, 3, 5, 7]

# 4. START THE CROPPING PROCESS (Updated to search all sub-folders!)
print("📸 Scanning for images inside all sub-folders...")
crop_counter = 0
found_any_images = False

# os.walk travels deep into every sub-folder automatically!
for root, dirs, files in os.walk(input_folder):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            found_any_images = True
            img_path = os.path.join(root, f) # Gets the exact deep path to the image
            
            original_img = cv2.imread(img_path)
            if original_img is None:
                continue
                
            # Run YOLO11 detection
            results = model(img_path, stream=True)
            
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    
                    # Check if the detected object is a vehicle/pedestrian
                    if class_id in TRAFFIC_CLASSES:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        # Crop the object
                        cropped_img = original_img[y1:y2, x1:x2]
                        
                        # Save the crop with a unique name
                        label = model.names[class_id]
                        crop_name = f"{label}_{crop_counter}.jpg"
                        cv2.imwrite(os.path.join(output_folder, crop_name), cropped_img)
                        crop_counter += 1

if not found_any_images:
    print(f"❌ No images found anywhere inside '{input_folder}'.")
else:
    print(f"\n🎉 Success! Check your sidebar. '{output_folder}' now has {crop_counter} cropped objects!")