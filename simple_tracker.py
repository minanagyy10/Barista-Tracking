"""
Simple Barista Performance Tracking System
Supports ByteTrack and BoT-SORT tracking algorithms
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple
from dataclasses import dataclass

# Add ByteTracker to path
sys.path.append('/Applications/TH/MLAD/bytetracker-0.3.2')

# Try to import tracking algorithms
try:
    from bot_sort import BoTSORT
    BOT_SORT_AVAILABLE = True
except ImportError:
    BOT_SORT_AVAILABLE = False

try:
    from bytetracker.byte_tracker import BYTETracker
    BYTETRACK_AVAILABLE = True
except ImportError:
    BYTETRACK_AVAILABLE = False

@dataclass
class BaristaStats:
    """Track individual barista performance metrics"""
    id: int
    total_cups: int = 0
    time_at_counter: float = 0.0
    time_in_work_zone: float = 0.0
    efficiency_score: float = 0.0

@dataclass
class Detection:
    """Single detection result"""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_name: str

class SimpleBaristaTracker:
    """Simple barista tracker with ByteTrack and BoT-SORT support"""
    
    def __init__(self, model_path: str = None, tracker_type: str = "auto"):
        self.model_path = model_path
        self.tracker_type = tracker_type
        self.model = None
        self.tracker = None
        self.barista_stats: Dict[int, BaristaStats] = {}
        self.work_zones = {
            "counter": (100, 100, 400, 300),
            "prep_area": (400, 100, 700, 300),
            "serving_table": (700, 100, 1000, 300),
            "coffee_station": (100, 300, 400, 600)
        }
        self.total_cups_served = 0
        self.start_time = time.time()
        
        self._initialize_model()
        self._initialize_tracker()
    
    def _initialize_model(self):
        """Initialize YOLO model"""
        if self.model_path and os.path.exists(self.model_path):
            self.model = YOLO(self.model_path)
        else:
            self.model = YOLO('yolov8n.pt')
    
    def _initialize_tracker(self):
        """Initialize tracking algorithm"""
        if self.tracker_type == "auto":
            if BOT_SORT_AVAILABLE:
                self.tracker_type = "bot_sort"
                self.tracker = BoTSORT()
            elif BYTETRACK_AVAILABLE:
                self.tracker_type = "byte_track"
                self.tracker = BYTETracker()
            else:
                raise RuntimeError("No tracking algorithms available. Install ByteTrack or BoT-SORT.")
        elif self.tracker_type == "bot_sort":
            if BOT_SORT_AVAILABLE:
                self.tracker = BoTSORT()
            else:
                raise RuntimeError("BoT-SORT not available.")
        elif self.tracker_type == "byte_track":
            if BYTETRACK_AVAILABLE:
                self.tracker = BYTETracker()
            else:
                raise RuntimeError("ByteTrack not available.")
        else:
            raise ValueError(f"Unknown tracker type: {self.tracker_type}")
        
        print(f"✅ Using {self.tracker_type} tracker")
    
    def _get_zone_from_position(self, x: int, y: int) -> str:
        """Determine which work zone a position belongs to"""
        for zone_name, (x1, y1, x2, y2) in self.work_zones.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return zone_name
        return "unknown"
    
    def _calculate_efficiency_score(self, barista_id: int) -> float:
        """Calculate efficiency score"""
        stats = self.barista_stats[barista_id]
        cups_per_hour = (stats.total_cups * 3600) / max(stats.time_at_counter, 1)
        zone_utilization = stats.time_in_work_zone / max(stats.time_at_counter, 1)
        return min(cups_per_hour * 0.5 + zone_utilization * 0.5, 100.0)
    
    def detect_objects(self, frame: np.ndarray) -> List[Detection]:
        """Detect objects in frame using YOLO"""
        results = self.model(frame, verbose=False)
        detections = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.model.names[class_id]
                    
                    detections.append(Detection(
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        confidence=float(confidence),
                        class_name=class_name
                    ))
        
        return detections
    
    def track_objects(self, detections: List[Detection]) -> Dict[int, Detection]:
        """Track objects using the selected tracking algorithm"""
        if len(detections) == 0:
            return {}
        
        # Convert detections to tracker format
        dets = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            dets.append([x1, y1, x2, y2, det.confidence])
        
        # Update tracker
        if self.tracker_type == "bot_sort":
            tracked_objects = self.tracker.update(np.array(dets), frame=None)
        elif self.tracker_type == "byte_track":
            # ByteTracker 0.3.2 expects [x1, y1, x2, y2, score, class_id]
            byte_dets = []
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                byte_dets.append([x1, y1, x2, y2, det.confidence, 0])  # class_id = 0 for person
            
            tracked_objects = self.tracker.update(torch.from_numpy(np.array(byte_dets)).float(), None)
        
        # Map tracked objects to detections
        tracked_detections = {}
        for track in tracked_objects:
            track_id = int(track[4])
            x1, y1, x2, y2 = track[:4]
            
            # Find matching detection
            for det in detections:
                if (abs(det.bbox[0] - x1) < 10 and abs(det.bbox[1] - y1) < 10):
                    tracked_detections[track_id] = det
                    break
        
        return tracked_detections
    
    def update_barista_stats(self, tracked_objects: Dict[int, Detection]):
        """Update barista performance statistics"""
        current_time = time.time()
        
        # Process detections
        for track_id, detection in tracked_objects.items():
            if detection.class_name == "person":
                x1, y1, x2, y2 = detection.bbox
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                # Get or create barista stats
                if track_id not in self.barista_stats:
                    self.barista_stats[track_id] = BaristaStats(id=track_id)
                
                stats = self.barista_stats[track_id]
                
                # Update zone tracking
                current_zone = self._get_zone_from_position(center_x, center_y)
                
                # Update time in zones
                time_delta = 1.0 / 30  # 30 FPS
                stats.time_at_counter += time_delta
                
                if current_zone in self.work_zones:
                    stats.time_in_work_zone += time_delta
                
                # Update efficiency score
                stats.efficiency_score = self._calculate_efficiency_score(track_id)
        
        # Count cups handled by each barista
        cup_detections = [det for det in tracked_objects.values() 
                         if det.class_name == "coffee_cup"]
        
        for cup_det in cup_detections:
            cup_x1, cup_y1, cup_x2, cup_y2 = cup_det.bbox
            cup_center_x = (cup_x1 + cup_x2) // 2
            cup_center_y = (cup_y1 + cup_y2) // 2
            
            # Find nearest barista
            min_distance = float('inf')
            nearest_barista = None
            
            for barista_id, stats in self.barista_stats.items():
                if barista_id in tracked_objects:
                    barista_det = tracked_objects[barista_id]
                    bx1, by1, bx2, by2 = barista_det.bbox
                    barista_center_x = (bx1 + bx2) // 2
                    barista_center_y = (by1 + by2) // 2
                    
                    distance = np.sqrt((cup_center_x - barista_center_x)**2 + 
                                     (cup_center_y - barista_center_y)**2)
                    
                    if distance < min_distance:
                        min_distance = distance
                        nearest_barista = barista_id
            
            # If cup is close to a barista, count it
            if nearest_barista and min_distance < 100:
                self.barista_stats[nearest_barista].total_cups += 1
                self.total_cups_served += 1
    
    def draw_overlay(self, frame: np.ndarray, tracked_objects: Dict[int, Detection]) -> np.ndarray:
        """Draw tracking overlay on frame"""
        overlay = frame.copy()
        
        # Draw work zones
        for zone_name, (x1, y1, x2, y2) in self.work_zones.items():
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(overlay, zone_name, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Draw tracked objects
        for track_id, detection in tracked_objects.items():
            x1, y1, x2, y2 = detection.bbox
            confidence = detection.confidence
            
            # Color based on class
            if detection.class_name == "person":
                color = (0, 255, 0)  # Green for baristas
                label = f"Barista {track_id}"
            elif detection.class_name == "coffee_cup":
                color = (255, 0, 0)  # Blue for cups
                label = "Coffee Cup"
            else:
                color = (0, 0, 255)  # Red for other objects
                label = detection.class_name
            
            # Draw bounding box
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.putText(overlay, f"{label} ({confidence:.2f})", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw performance stats
        y_offset = 30
        cv2.putText(overlay, f"Tracker: {self.tracker_type.upper()}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        
        cv2.putText(overlay, f"Total Cups: {self.total_cups_served}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        
        for barista_id, stats in self.barista_stats.items():
            cv2.putText(overlay, 
                       f"Barista {barista_id}: {stats.total_cups} cups, "
                       f"Efficiency: {stats.efficiency_score:.1f}%", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20
        
        return overlay
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame"""
        # Store frame dimensions for ByteTracker
        self._frame_height, self._frame_width = frame.shape[:2]
        
        # Detect objects
        detections = self.detect_objects(frame)
        
        # Track objects
        tracked_objects = self.track_objects(detections)
        
        # Update statistics
        self.update_barista_stats(tracked_objects)
        
        # Draw overlay
        return self.draw_overlay(frame, tracked_objects)
    
    def generate_report(self) -> Dict:
        """Generate performance report"""
        current_time = time.time()
        session_duration = current_time - self.start_time
        
        report = {
            'session_info': {
                'duration_minutes': session_duration / 60,
                'total_cups_served': self.total_cups_served,
                'tracker_type': self.tracker_type
            },
            'barista_performance': {}
        }
        
        for barista_id, stats in self.barista_stats.items():
            report['barista_performance'][f'barista_{barista_id}'] = {
                'total_cups': stats.total_cups,
                'time_at_counter_minutes': stats.time_at_counter / 60,
                'time_in_work_zone_minutes': stats.time_in_work_zone / 60,
                'efficiency_score': stats.efficiency_score
            }
        
        return report
    
    def save_report(self, filename: str = None):
        """Save performance report to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"barista_report_{self.tracker_type}_{timestamp}.json"
        
        report = self.generate_report()
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Report saved: {filename}")
        return filename

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Simple Barista Performance Tracker")
    parser.add_argument("--tracker", choices=["auto", "bot_sort", "byte_track"], 
                       default="auto", help="Tracking algorithm")
    parser.add_argument("--model", type=str, help="Path to trained model")
    parser.add_argument("--video", type=str, default="0", help="Video source (0 for webcam, path for video file)")
    parser.add_argument("--output", type=str, help="Output video file path (e.g. output.mp4)")
    parser.add_argument("--no-display", action="store_true", help="Don't display video while processing")
    
    args = parser.parse_args()
    
    try:
        # Initialize tracker
        tracker = SimpleBaristaTracker(model_path=args.model, tracker_type=args.tracker)
        
        # Open video capture
        if args.video == "0":
            cap = cv2.VideoCapture(0)  # Webcam
            video_source_name = "webcam"
        else:
            cap = cv2.VideoCapture(args.video)  # Video file
            video_source_name = os.path.basename(args.video)
        
        if not cap.isOpened():
            print("Error: Could not open video source")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"✅ Video loaded: {video_source_name}")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Total frames: {total_frames}")
        
        # Setup video writer if output path is specified
        video_writer = None
        if args.output:
            output_path = args.output
            # Use MP4V codec for better compatibility
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"📹 Output will be saved to: {output_path}")
        
        print(f"\n🚀 Starting barista tracking with {tracker.tracker_type}...")
        if not args.no_display:
            print("Press 'q' to quit, 'r' to generate report, 's' to save report")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            processed_frame = tracker.process_frame(frame)
            
            # Write to output video if specified
            if video_writer is not None:
                video_writer.write(processed_frame)
            
            # Display frame (unless --no-display is specified)
            if not args.no_display:
                cv2.imshow('Barista Performance Tracker', processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    report = tracker.generate_report()
                    print("\n=== PERFORMANCE REPORT ===")
                    print(json.dumps(report, indent=2))
                elif key == ord('s'):
                    tracker.save_report()
            
            # Show progress
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps_current = frame_count / elapsed
                progress = (frame_count / total_frames * 100) if total_frames > 0 else 0
                print(f"Processing: {frame_count}/{total_frames} frames ({progress:.1f}%) - {fps_current:.1f} FPS", end='\r')
        
        # Cleanup
        cap.release()
        if video_writer is not None:
            video_writer.release()
            print(f"\n✅ Output video saved: {args.output}")
        
        if not args.no_display:
            cv2.destroyAllWindows()
        
        # Generate final report
        report_file = tracker.save_report()
        
        # Print summary
        print("\n" + "="*50)
        print("📊 PROCESSING COMPLETE")
        print("="*50)
        print(f"Total frames processed: {frame_count}")
        print(f"Processing time: {time.time() - start_time:.2f} seconds")
        if args.output:
            print(f"Output video: {args.output}")
        print(f"Performance report: {report_file}")
        print("="*50)
        
    except RuntimeError as e:
        print(f"❌ Error: {e}")
        print("Install a tracking algorithm:")
        print("pip3 install git+https://github.com/ifzhang/ByteTrack.git")
    except ValueError as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
