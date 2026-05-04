#!/bin/bash
# Barista Performance Tracking - Usage Examples

echo "☕ Barista Performance Tracking - Usage Examples"
echo "================================================"
echo ""

# Example 1: Run with webcam
echo "Example 1: Run with webcam"
echo "python3 simple_tracker.py --tracker byte_track --video 0"
echo ""

# Example 2: Run with video file
echo "Example 2: Run with video file"
echo "python3 simple_tracker.py --tracker byte_track --video \"my_video.mp4\""
echo ""

# Example 3: Run with absolute path
echo "Example 3: Run with absolute path"
echo "python3 simple_tracker.py --tracker byte_track --video \"/Users/yourname/Videos/cafe.mp4\""
echo ""

# Example 4: Run with custom model
echo "Example 4: Run with custom trained model"
echo "python3 simple_tracker.py --tracker byte_track --video \"video.mp4\" --model \"best_barista_model.pt\""
echo ""

# Example 5: Your current video
echo "Example 5: Your current barista vlog video"
echo "python3 simple_tracker.py --tracker byte_track --video \"[Barista Vlog] Working in a Cafe (No BGM, No Subtitles)  Coffee Shop  Cafe Ambience.mp4\""
echo ""

echo "Controls:"
echo "  'q' - Quit and save report"
echo "  'r' - Generate report in console"
echo "  's' - Save report to JSON file"
echo ""

echo "Output:"
echo "  Report saved as: barista_report_byte_track_YYYYMMDD_HHMMSS.json"

