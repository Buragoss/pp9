from dataclasses import dataclass
from typing import List, Optional
from enum import Enum
import numpy as np
from ultralytics import YOLO
import cv2


@dataclass
class DetectedObject:

    class_name: str
    confidence: float
    center_x: float
    center_y: float
    area: float


class Action(Enum):
    STOP = "stop"
    FORWARD = "forward"
    LEFT = "left"
    RIGHT = "right"
    SEARCH = "search"


class VisionSensor:

    
    def __init__(
        self,
        model_path: str = 'yolov8n.pt',
        confidence: float = 0.5,
        classes: Optional[List[str]] = None
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.classes = classes  
    
    def read(self, frame: np.ndarray) -> List[DetectedObject]:
        results = self.model(frame, verbose=False)
        objects = []
        
        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < self.confidence:
                    continue
                
                cls_id = int(box.cls[0])
                name = self.model.names[cls_id]
                
                if self.classes and name not in self.classes:
                    continue
                
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                objects.append(DetectedObject(
                    class_name=name,
                    confidence=conf,
                    center_x=(x1 + x2) / 2,
                    center_y=(y1 + y2) / 2,
                    area=(x2 - x1) * (y2 - y1)
                ))
        
        return objects


class SimpleVisionController:

    
    def __init__(self, danger_area: float = 40000):
        self.danger_area = danger_area
    
    def decide(
        self,
        objects: List[DetectedObject],
        frame_width: int = 640
    ) -> tuple[Action, str]:
        if not objects:
            return Action.FORWARD, 
        
        closest = max(objects, key=lambda o: o.area)
        
        if closest.area > self.danger_area:
            return Action.STOP, f"Danger! {closest.class_name} too close (area={closest.area:.0f})"
        
        return Action.FORWARD, f"Safe: {closest.class_name} ahead but far enough"


def demo(image_path: str = "12.jpg"):

    obstacle_classes = ['person', 'car', 'truck', 'chair', 'bottle', 'dog', 'cat']
    
    sensor = VisionSensor(confidence=0.4, classes=obstacle_classes)
    controller = SimpleVisionController(danger_area=40000)
    
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Ошибка у тебя ты тупой '{image_path}'")

        return
    
    h, w = frame.shape[:2]
    

    objects = sensor.read(frame)
    print(f"Обнаружено объектов: {len(objects)}")
    for obj in objects:
        print(f"  {obj.class_name}: {obj.confidence:.1%}, центр=({obj.center_x:.0f},{obj.center_y:.0f}), площадь={obj.area:.0f}")
    
    action, reason = controller.decide(objects, frame_width=w)

    
    # Визуализация
    for obj in objects:
        cx, cy = int(obj.center_x), int(obj.center_y)
        cv2.circle(frame, (cx, cy), 12, (0, 255, 0), -1)
        label = f"{obj.class_name} {obj.confidence:.0%}"
        cv2.putText(frame, label, (cx - 60, cy - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    color = (0, 0, 255) if action == Action.STOP else (0, 255, 0)
    cv2.putText(frame, f"Action: {action.value}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    
    cv2.imshow("Vision Demo — Obstacle Avoidance for Line Follower", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    
    demo("12.jpg") 