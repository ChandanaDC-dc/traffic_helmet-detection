import cv2
import csv
import os
import easyocr
from ultralytics import YOLO
from datetime import datetime

# Load YOLO helmet detection model
helmet_model = YOLO("runs/detect/train/weights/best.pt")

# Load OCR reader
reader = easyocr.Reader(['en'])

def detect_video_with_plates(source, output_csv="detections_with_plates.csv", snapshot_dir="violators"):
    cap = cv2.VideoCapture(source)
    frame_id = 0

    # Create folder for violator snapshots
    os.makedirs(snapshot_dir, exist_ok=True)

    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "Class", "Confidence", "x1", "y1", "x2", "y2", "PlateNumber", "SnapshotPath"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1

            # Run helmet detection
            results = helmet_model(frame)

            for box in results[0].boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label = results[0].names[cls_id]

                plate_number = ""
                snapshot_path = ""

                if label == "Without Helmet":
                    # Extract ROI (Region of Interest) below head box
                    roi_y1 = min(frame.shape[0], y2 + 20)
                    roi_y2 = min(frame.shape[0], y2 + 100)
                    roi_x1 = max(0, x1 - 50)
                    roi_x2 = min(frame.shape[1], x2 + 50)

                    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

                    if roi.size > 0:
                        ocr_results = reader.readtext(roi)
                        if ocr_results:
                            plate_number = ocr_results[0][1]

                    # Save snapshot of violator (cropped region)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snapshot_filename = f"{snapshot_dir}/frame{frame_id}_{plate_number}_{timestamp}.jpg"
                    cv2.imwrite(snapshot_filename, frame[y1:y2, x1:x2])
                    snapshot_path = snapshot_filename

                # Save info in CSV
                writer.writerow([frame_id, label, conf, x1, y1, x2, y2, plate_number, snapshot_path])

            # Show live output
            annotated_frame = results[0].plot()
            cv2.imshow("Helmet + Plate Detection", annotated_frame)

            # Press 'q' to quit webcam/video
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Detection results saved to {output_csv}")
    print(f"[INFO] Snapshots saved in folder: {snapshot_dir}")


# -------------------------
# 🚀 Main execution with user choice
if __name__ == "__main__":
    print("Choose Input Source:")
    print("1. Webcam")
    print("2. Video File")
    choice = input("Enter choice (1/2): ").strip()

    if choice == "1":
        detect_video_with_plates(0)   # Webcam
    elif choice == "2":
        video_path = input("Enter full video file path: ").strip()
        detect_video_with_plates(video_path)
    else:
        print("❌ Invalid choice! Please run again.")
