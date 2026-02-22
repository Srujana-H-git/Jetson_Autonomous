"""
Main autonomous system: runs camera, lane detection and cone detection in parallel.

Processes:
 - Camera_Process: captures frames and feeds queues
 - Lane_Process: computes lane center and steering angle
 - Cone_Process: runs YOLO cone detection and sets stop flag

Shared state: `vehicle_state` (multiprocessing.Manager().dict)

This is production-oriented but uses placeholders for serial communication to Raspberry Pi
and motor driver. Replace `SerialPlaceholder` with `serial.Serial` calls when deploying.
"""
from multiprocessing import Process, Queue, Manager
import multiprocessing
import time
import os
import cv2
import numpy as np

try:
    import torch
except Exception:
    torch = None

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


class SerialPlaceholder:
    def __init__(self, name='device'):
        self.name = name

    def write(self, data):
        print(f'[SERIAL {self.name}] ->', data)

    def close(self):
        pass


def Camera_Process(q_lane: Queue, q_cone: Queue, vehicle_state):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Camera_Process: Could not open camera')
        vehicle_state['running'] = False
        return

    while vehicle_state.get('running', True):
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        # Resize for consistent processing
        h, w = frame.shape[:2]
        target_w = 1280 if w > 1280 else w
        if w != target_w:
            frame = cv2.resize(frame, (target_w, int(h * target_w / w)))

        # Non-blocking put (drop if queues full)
        try:
            if not q_lane.full():
                q_lane.put(frame, False)
        except Exception:
            pass
        try:
            if not q_cone.full():
                q_cone.put(frame.copy(), False)
        except Exception:
            pass

    cap.release()


def simple_lane_detector(frame):
    # Fallback lane detection: returns lane_mask (BGR) and steering angle [-50,50]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    h, w = edges.shape
    mask = np.zeros_like(edges)
    # Region of interest - lower half
    polygon = np.array([[(0, h), (0, int(h * 0.6)), (w, int(h * 0.6)), (w, h)]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    cropped = cv2.bitwise_and(edges, mask)
    lines = cv2.HoughLinesP(cropped, 1, np.pi / 180, 50, maxLineGap=50, minLineLength=50)

    left_x = []
    right_x = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            slope = (y2 - y1) / (x2 - x1 + 1e-6)
            if abs(slope) < 0.3:
                continue
            if slope < 0:
                left_x.append((x1 + x2) // 2)
            else:
                right_x.append((x1 + x2) // 2)

    lane_mask = cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR)
    center_x = w // 2
    if left_x and right_x:
        left_mean = int(np.mean(left_x))
        right_mean = int(np.mean(right_x))
        road_center = (left_mean + right_mean) // 2
        offset = road_center - center_x
    elif left_x:
        road_center = int(np.mean(left_x)) + 200
        offset = road_center - center_x
    elif right_x:
        road_center = int(np.mean(right_x)) - 200
        offset = road_center - center_x
    else:
        offset = 0

    # Map offset to steering angle [-50,50]
    max_offset = max(center_x, 1)
    angle = (offset / max_offset) * 50
    angle = max(-50, min(50, int(angle)))

    # Visual overlay
    vis = frame.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(vis, f'Angle: {angle}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

    return vis, angle


def Lane_Process(q_lane: Queue, q_lane_vis: Queue, vehicle_state, model_path='lane_model.pth'):
    # Try to load a TuSimple lane model if available, else fall back to simple detector
    use_model = False
    lane_net = None
    if torch is not None and os.path.exists(model_path):
        try:
            lane_net = torch.load(model_path, map_location='cpu')
            lane_net.eval()
            use_model = True
            print('Lane_Process: Loaded lane model')
        except Exception as e:
            print('Lane_Process: Failed to load lane model, using fallback:', e)

    while vehicle_state.get('running', True):
        try:
            frame = q_lane.get(timeout=0.5)
        except Exception:
            continue

        if use_model and lane_net is not None:
            # Placeholder: implement model-specific pre/post-processing as needed
            try:
                img = cv2.resize(frame, (800, 288))  # example size
                inp = img[:, :, ::-1].transpose(2, 0, 1) / 255.0
                inp = np.expand_dims(inp, 0).astype('float32')
                with torch.no_grad():
                    tensor = torch.tensor(inp)
                    pred = lane_net(tensor)
                # Here we'd parse predictions to compute lane center; fallback to simple
                vis, angle = simple_lane_detector(frame)
            except Exception:
                vis, angle = simple_lane_detector(frame)
        else:
            vis, angle = simple_lane_detector(frame)

        vehicle_state['steering_angle'] = int(angle)
        # Send visualization
        try:
            if not q_lane_vis.full():
                q_lane_vis.put(vis, False)
        except Exception:
            pass


def Cone_Process(q_cone: Queue, q_cone_vis: Queue, vehicle_state, model_path='best_cone_model.pt', conf_threshold=0.7):
    # Load YOLO model if available
    use_yolo = False
    yolo = None
    if YOLO is not None and os.path.exists(model_path):
        try:
            yolo = YOLO(model_path)
            use_yolo = True
            print('Cone_Process: Loaded YOLO model')
        except Exception as e:
            print('Cone_Process: Failed to load YOLO model, will try pretrained fallback', e)

    if YOLO is not None and not use_yolo:
        try:
            yolo = YOLO('yolov8n.pt')
            print('Cone_Process: Loaded pretrained YOLOv8n')
        except Exception:
            yolo = None

    while vehicle_state.get('running', True):
        try:
            frame = q_cone.get(timeout=0.5)
        except Exception:
            continue

        vis = frame.copy()
        stop_flag = False
        if yolo is not None:
            try:
                results = yolo(frame)
                res = results[0]
                if len(res.boxes) > 0:
                    boxes = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    cls = res.boxes.cls.cpu().numpy()
                    for (x1, y1, x2, y2), conf, c in zip(boxes, confs, cls):
                        if conf >= conf_threshold:
                            stop_flag = True
                            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                            cv2.putText(vis, f'cone {conf:.2f}', (int(x1), int(y1)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            except Exception as e:
                print('Cone_Process inference error:', e)

        vehicle_state['stop_condition'] = bool(stop_flag)
        try:
            if not q_cone_vis.full():
                q_cone_vis.put(vis, False)
        except Exception:
            pass


def main_loop(q_lane_vis: Queue, q_cone_vis: Queue, vehicle_state, pi_serial, motor_serial):

    import datetime
    import csv
    import os

    cv2.namedWindow('Autonomy', cv2.WINDOW_NORMAL)
    last_lane = None
    last_cone = None

    # --- Session logging setup ---
    session_dir = os.path.join(os.path.dirname(__file__), 'session_logs')
    os.makedirs(session_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    video_path = os.path.join(session_dir, f'session_{timestamp}.avi')
    log_path = os.path.join(session_dir, f'session_{timestamp}_decisions.csv')

    video_writer = None
    log_file = open(log_path, 'w', newline='')
    log_writer = csv.writer(log_file)
    log_writer.writerow(['frame_idx', 'decision', 'steering_angle'])
    frame_idx = 0

    try:
        while vehicle_state.get('running', True):
            # Read latest visualizations if available
            try:
                last_lane = q_lane_vis.get_nowait()
            except Exception:
                pass
            try:
                last_cone = q_cone_vis.get_nowait()
            except Exception:
                pass

            if last_lane is None and last_cone is None:
                time.sleep(0.02)
                continue

            # Combine visuals
            base = last_cone if last_cone is not None else last_lane
            overlay = last_lane if last_lane is not None else last_cone
            try:
                combined = cv2.addWeighted(base, 0.7, overlay, 0.3, 0) if (base is not None and overlay is not None) else (base if base is not None else overlay)
            except Exception:
                combined = base if base is not None else overlay

            # Decisions
            stop = bool(vehicle_state.get('stop_condition', False))
            angle = int(vehicle_state.get('steering_angle', 0))

            if stop:
                pi_serial.write(b'STOP')
                steering_value = 0
                decision = 'STOP'
            else:
                pi_serial.write(b'FORWARD')
                steering_value = angle  # send angle
                decision = 'GO'

            # Send steering to motor (placeholder)
            motor_serial.write(f'STEER:{steering_value}'.encode())

            # Overlay text
            if combined is not None:
                status_text = f"STOP" if stop else f"GO | Angle:{angle}"
                color = (0,0,255) if stop else (0,255,0)
                cv2.putText(combined, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
                cv2.imshow('Autonomy', combined)

                # --- Video recording setup ---
                if video_writer is None:
                    h, w = combined.shape[:2]
                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*'XVID'),
                        20.0,  # FPS
                        (w, h)
                    )
                video_writer.write(combined)

                # --- Decision logging ---
                log_writer.writerow([frame_idx, decision, angle])
                frame_idx += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                vehicle_state['running'] = False
                break
    finally:
        if video_writer is not None:
            video_writer.release()
        log_file.close()
        cv2.destroyAllWindows()


def run_system():
    multiprocessing.set_start_method('spawn', force=True)
    manager = Manager()
    vehicle_state = manager.dict()
    vehicle_state['running'] = True
    vehicle_state['stop_condition'] = False
    vehicle_state['steering_angle'] = 0

    # Queues
    q_lane = Queue(maxsize=2)
    q_cone = Queue(maxsize=2)
    q_lane_vis = Queue(maxsize=2)
    q_cone_vis = Queue(maxsize=2)

    # Serial placeholders (replace with serial.Serial('/dev/ttyS0', 115200) etc.)
    pi_serial = SerialPlaceholder('raspberry-pi')
    motor_serial = SerialPlaceholder('motor-driver')

    cam_p = Process(target=Camera_Process, args=(q_lane, q_cone, vehicle_state), name='Camera')
    lane_p = Process(target=Lane_Process, args=(q_lane, q_lane_vis, vehicle_state), name='Lane')
    cone_p = Process(target=Cone_Process, args=(q_cone, q_cone_vis, vehicle_state), name='Cone')

    cam_p.start()
    lane_p.start()
    cone_p.start()

    try:
        main_loop(q_lane_vis, q_cone_vis, vehicle_state, pi_serial, motor_serial)
    except KeyboardInterrupt:
        vehicle_state['running'] = False

    # Shutdown
    vehicle_state['running'] = False
    cam_p.join(timeout=2)
    lane_p.join(timeout=2)
    cone_p.join(timeout=2)
    pi_serial.close()
    motor_serial.close()


if __name__ == '__main__':
    run_system()
