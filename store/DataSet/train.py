from ultralytics import YOLO

if __name__ == "__main__":
    # 1. Load model pretrained YOLOv8 (versi nano)
    model = YOLO("yolov8n.pt")

    # 2. Path ke file data.yaml di dalam folder dataset kamu
    yaml_path = r"C:\KULIAH\Tugas\SMT 5\deep learning\DataSet\data.yaml"

    # 3. Mulai proses training menggunakan CPU
    results = model.train(
        data=yaml_path,
        epochs=50,         # Jumlah iterasi pelatihan
        imgsz=640,         # Ukuran gambar (640x640)
        batch=16,          # Ukuran batch
        project=r"C:\KULIAH\Tugas\SMT 5\deep learning\DataSet\runs",
        name="obstacle_model",
        device='cpu'       # Diubah ke 'cpu' agar sesuai dengan PyTorch CPU milikmu
    )

    print("Training selesai! Model terbaik tersimpan di folder runs/obstacle_model/weights/best.pt")