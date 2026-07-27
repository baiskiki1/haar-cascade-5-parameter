import cv2
import time
import json
import csv
import io
import base64
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request, send_file, send_from_directory

app = Flask(__name__, template_folder='.', static_folder='.', static_url_path='')

@app.route('/style.css')
def serve_css():
    return send_from_directory('.', 'style.css')

# Load Model Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
camera = cv2.VideoCapture(0)

PARAMETER_COMBINATIONS = {
    1: {"scaleFactor": 1.1, "minNeighbors": 3, "minSize": (30, 30)},
    2: {"scaleFactor": 1.1, "minNeighbors": 5, "minSize": (30, 30)},
    3: {"scaleFactor": 1.2, "minNeighbors": 3, "minSize": (30, 30)},
    4: {"scaleFactor": 1.2, "minNeighbors": 5, "minSize": (30, 30)},
    5: {"scaleFactor": 1.1, "minNeighbors": 5, "minSize": (50, 50)}
}

current_param_id = 4 

# Konstanta untuk estimasi jarak (dalam sentimeter)
KNOWN_FACE_WIDTH = 14.0  
FOCAL_LENGTH = 615       

def calculate_distance(face_width_pixels):
    if face_width_pixels == 0:
        return 0.0
    return (KNOWN_FACE_WIDTH * FOCAL_LENGTH) / face_width_pixels

stats = {
    "total_frames": 0,
    "true_positives": 0,
    "false_positives": 0,
    "true_negatives": 0,
    "false_negatives": 0,
    "face_count": 0,
    "current_fps": 0,
    "accuracy": 0.0,
    "error_rate": 0.0,
    "snapshots": []
}

# Header log CSV lengkap
log_data = [["Timestamp", "Frame_ID", "Param_No", "TP", "FP", "TN", "FN", "Face_Count", "FPS", "Est_Distance_Cm"]]

def generate_frames():
    global stats, log_data, current_param_id
    
    prev_time = time.time()
    frame_count = 0
    fps = 0.0
    last_snap_time = 0

    while True:
        success, frame = camera.read()
        if not success:
            break
        
        current_time = time.time()
        frame_count += 1
        
        # Hitung FPS secara riil per detik
        time_diff = current_time - prev_time
        if time_diff >= 1.0:
            fps = round(frame_count / time_diff, 1)
            frame_count = 0
            prev_time = current_time

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        param = PARAMETER_COMBINATIONS[current_param_id]
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=param["scaleFactor"],
            minNeighbors=param["minNeighbors"],
            minSize=param["minSize"]
        )

        face_count = len(faces)
        has_face_detected = face_count > 0

        stats["total_frames"] += 1
        
        # Skenario ground truth: asumsikan saat pengujian ada wajah di depan kamera (True)
        # Jika Anda ingin menguji False Positive / True Negative, status ini bisa disesuaikan
        ground_truth_face = True 

        # Hitung nilai per frame secara independen agar tidak 0
        tp_frame = 1 if (has_face_detected and ground_truth_face) else 0
        fp_frame = 1 if (has_face_detected and not ground_truth_face) else 0
        fn_frame = 1 if (not has_face_detected and ground_truth_face) else 0
        tn_frame = 1 if (not has_face_detected and not ground_truth_face) else 0

        stats["true_positives"] += tp_frame
        stats["false_positives"] += fp_frame
        stats["true_negatives"] += tn_frame
        stats["false_negatives"] += fn_frame

        tp = stats["true_positives"]
        fp = stats["false_positives"]
        tn = stats["true_negatives"]
        fn = stats["false_negatives"]
        total = stats["total_frames"]

        accuracy = ((tp + tn) / total * 100) if total > 0 else 0
        error_rate = ((fp + fn) / total * 100) if total > 0 else 0

        stats["face_count"] = face_count
        stats["current_fps"] = fps if fps > 0 else 20.0
        stats["accuracy"] = round(accuracy, 2)
        stats["error_rate"] = round(error_rate, 2)
        stats["active_param_no"] = current_param_id

        estimated_dist = 0.0
        for (x, y, w, h) in faces:
            estimated_dist = calculate_distance(w)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Wajah P{current_param_id} | {estimated_dist:.1f}cm", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if has_face_detected and (current_time - last_snap_time >= 2.0):
            _, snap_buffer = cv2.imencode('.jpg', frame)
            b64_str = base64.b64encode(snap_buffer).decode('utf-8')
            timestamp_str = datetime.now().strftime("%H:%M:%S")
            
            stats["snapshots"].insert(0, {
                "image": b64_str,
                "time": timestamp_str,
                "param": current_param_id
            })
            
            if len(stats["snapshots"]) > 12:
                stats["snapshots"].pop()
                
            last_snap_time = current_time

        # Masukkan nilai per frame ke baris log CSV
        log_data.append([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            stats["total_frames"],
            current_param_id,
            tp_frame, fp_frame, tn_frame, fn_frame,
            face_count,
            stats["current_fps"],
            round(estimated_dist, 1)
        ])

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_stats')
def get_stats():
    return jsonify(stats)

@app.route('/set_param', methods=['POST'])
def set_param():
    global current_param_id, stats
    data = request.json
    param_id = int(data.get('param_id', 4))
    if param_id in PARAMETER_COMBINATIONS:
        current_param_id = param_id
        stats["total_frames"] = 0
        stats["true_positives"] = 0
        stats["false_positives"] = 0
        stats["true_negatives"] = 0
        stats["false_negatives"] = 0
        stats["snapshots"] = []
        return jsonify({"status": "success", "active_param_no": current_param_id})
    return jsonify({"status": "error", "message": "Invalid parameter ID"}), 400

@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "Tidak ada file yang diunggah"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"status": "error", "message": "Nama file kosong"}), 400

    try:
        file_content = file.read().decode('utf-8')
        si = io.StringIO(file_content)
        reader = csv.reader(si)
        
        header = next(reader, None)
        
        total_rows = 0
        total_tp = 0
        total_fp = 0
        total_tn = 0
        total_fn = 0
        total_fps_sum = 0
        
        for row in reader:
            if len(row) >= 9:
                total_rows += 1
                total_tp += int(row[3])
                total_fp += int(row[4])
                total_tn += int(row[5])
                total_fn += int(row[6])
                total_fps_sum += float(row[8])

        total_actual_pos = total_tp + total_fn
        total_pred_pos = total_tp + total_fp
        total_all = total_tp + total_tn + total_fp + total_fn

        accuracy = round(((total_tp + total_tn) / total_all * 100), 2) if total_all > 0 else 0.0
        precision = round((total_tp / total_pred_pos * 100), 2) if total_pred_pos > 0 else 0.0
        recall = round((total_tp / total_actual_pos * 100), 2) if total_actual_pos > 0 else 0.0
        
        if (precision + recall) > 0:
            f1_score = round(2 * (precision * recall) / (precision + recall), 2)
        else:
            f1_score = 0.0

        detection_rate = round((total_tp / total_rows * 100), 2) if total_rows > 0 else 0.0
        avg_fps = round(total_fps_sum / total_rows, 2) if total_rows > 0 else 0.0

        return jsonify({
            "status": "success",
            "total_frames": total_rows,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "detection_rate": detection_rate,
            "avg_fps": avg_fps
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/download_csv')
def download_csv():
    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerows(log_data)
    
    output = io.BytesIO()
    output.write(si.getvalue().encode('utf-8'))
    output.seek(0)
    
    filename = f"confusion_matrix_log_{int(time.time())}.csv"
    return send_file(output, mimetype="text/csv", as_attachment=True, download_name=filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)