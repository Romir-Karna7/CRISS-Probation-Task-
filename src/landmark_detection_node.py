#!/usr/bin/env python3
# --------------------------------------------------------------------------
# LandmarkDetectionNode
#
# two independent detectors run on every colour frame:
#
#   1. YOLO-World: zero-shot object detector driven by text prompts
#
#   2. Background anomaly detector: builds a running average of what
#      normal terrain looks like per camera. Flags any region that
#      differs significantly from that average, is large enough to
#      be a physical landmark, AND has sufficient colour saturation
#      to rule out grey/white terrain features and ArUco marker poles.
#
# Depth is not sampled here -- landmark_localization_node derives 3D
# position from the pointcloud topic instead.
#
# subscribes:
#   /cam/color/image_raw          (sensor_msgs/Image)
#
# publishes:
#   /landmark_detections          (mars_msgs/LandmarkDetection)
# --------------------------------------------------------------------------

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image

import cv2
from cv_bridge import CvBridge
import numpy as np
from ultralytics import YOLOWorld

from mars_msgs.msg import LandmarkDetection

CONFIDENCE_THRESHOLD = 0.30
DEFAULT_YOLO_PROMPTS = [
    "equipment",
    "tool",
    "container",
    "structure",
    "object",
    "box",
    "pole",
    "device",
]
DEFAULT_YOLO_MODEL = "yolov8s-world.pt"

MIN_CONTOUR_AREA = 4600  # pixels (~0.5% of 1280x720)
BACKGROUND_LEARNING_RATE = 0.01
ANOMALY_THRESHOLD = 40.0
MIN_ANOMALY_SATURATION = 40
MIN_SATURATED_PIXEL_FRACTION = 0.15
MORPHOLOGY_KERNEL_SIZE = 3
MORPHOLOGY_DILATE_ITERATIONS = 2
MORPHOLOGY_ERODE_ITERATIONS = 1

CAMERAS = {
    "front": "/cam_front",
    "left":  "/cam_left",
    "rear":  "/cam_rear",
    "right": "/cam_right",
}

IOU_MERGE_THRESHOLD = 0.3


class LandmarkDetectionNode(Node):
    def __init__(self):
        super().__init__("landmark_detection_node")

        self.bridge = CvBridge()
        self.model = YOLOWorld(DEFAULT_YOLO_MODEL)
        self.model.set_classes(DEFAULT_YOLO_PROMPTS)
        self.get_logger().info(f"YOLO-World loaded. Prompts: {DEFAULT_YOLO_PROMPTS}")

        self.backgrounds = {cam: None for cam in CAMERAS}

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.detection_pub = self.create_publisher(
            LandmarkDetection, "/landmark_detections", 10
        )

        for cam_name, topic_prefix in CAMERAS.items():
            color_topic = f"{topic_prefix}/color/image_raw"

            self.create_subscription(
                Image,
                color_topic,
                self._make_callback(cam_name),
                sensor_qos,
            )

            self.get_logger().info(f"Subscribed to {color_topic}")

        self.get_logger().info("LandmarkDetectionNode ready; waiting for frames...")

    def _make_callback(self, cam_name: str):
        def callback(color_msg: Image):
            self._process_frame(cam_name, color_msg)
        return callback

    def _process_frame(self, cam_name: str, color_msg: Image):

        try:
            color_frame = self.bridge.imgmsg_to_cv2(color_msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"[{cam_name}] cv_bridge error: {e}")
            return

        yolo_detections    = self._run_yolo(color_frame)
        anomaly_detections = self._run_anomaly_detector(cam_name, color_frame)

        all_detections = self._merge_detections(yolo_detections, anomaly_detections)

        for (x1, y1, x2, y2, source) in all_detections:
            snapshot_crop = color_frame[
                max(0, y1) : min(color_frame.shape[0], y2),
                max(0, x1) : min(color_frame.shape[1], x2),
            ]
            snapshot_msg = self.bridge.cv2_to_imgmsg(snapshot_crop, "bgr8")

            det = LandmarkDetection()
            det.camera_name  = cam_name
            det.source       = source
            det.class_name   = "unknown"
            det.confidence   = float(1.0)
            det.bbox_x       = float(x1)
            det.bbox_y       = float(y1)
            det.bbox_width   = float(x2 - x1)
            det.bbox_height  = float(y2 - y1)
            det.snapshot     = snapshot_msg
            det.stamp        = color_msg.header.stamp
            self.detection_pub.publish(det)

    def _run_yolo(self, color_frame: np.ndarray) -> list:
        results = self.model(color_frame, verbose=False)
        detections = []
        for box in results[0].boxes:
            confidence = float(box.conf[0])
            if confidence < CONFIDENCE_THRESHOLD:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            detections.append((x1, y1, x2, y2, "yolo"))
        return detections

    def _run_anomaly_detector(self, cam_name: str, color_frame: np.ndarray) -> list:
        """Detect anomalies by comparing to learned background."""
        gray = cv2.cvtColor(color_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

        if self.backgrounds[cam_name] is None:
            self.backgrounds[cam_name] = gray.copy()
            return []

        cv2.accumulateWeighted(gray, self.backgrounds[cam_name], BACKGROUND_LEARNING_RATE)
        diff = cv2.absdiff(gray, self.backgrounds[cam_name])
        _, mask = cv2.threshold(diff, ANOMALY_THRESHOLD, 255, cv2.THRESH_BINARY)

        kernel = np.ones((MORPHOLOGY_KERNEL_SIZE, MORPHOLOGY_KERNEL_SIZE), np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=MORPHOLOGY_DILATE_ITERATIONS)
        mask = cv2.erode(mask, kernel, iterations=MORPHOLOGY_ERODE_ITERATIONS)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hsv_frame = cv2.cvtColor(color_frame, cv2.COLOR_BGR2HSV)

        detections = []
        for contour in contours:
            if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            roi_sat = hsv_frame[y:y+h, x:x+w, 1]
            
            if roi_sat.size == 0:
                continue
            
            if (np.sum(roi_sat > MIN_ANOMALY_SATURATION) / roi_sat.size) >= MIN_SATURATED_PIXEL_FRACTION:
                detections.append((x, y, x + w, y + h, "anomaly"))

        return detections

    def _merge_detections(self, yolo_detections: list, anomaly_detections: list) -> list:
        """Merge detections, filtering anomalies that overlap with YOLO detections."""
        all_detections = list(yolo_detections)
        
        for a_box in anomaly_detections:
            if not any(self._iou(a_box, y_box) > IOU_MERGE_THRESHOLD for y_box in yolo_detections):
                all_detections.append(a_box)
        
        return all_detections

    def _iou(self, box_a: tuple, box_b: tuple) -> float:
        """Calculate intersection over union."""
        ax1, ay1, ax2, ay2 = box_a[:4]
        bx1, by1, bx2, by2 = box_b[:4]

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        
        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0


def main(args=None):
    rclpy.init(args=args)
    node = LandmarkDetectionNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
