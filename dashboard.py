"""
Streamlit Dashboard for Barista Performance Tracking
Real-time monitoring and analytics interface
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time
from datetime import datetime, timedelta
import threading
import queue
from barista_tracker import BaristaPerformanceTracker
import os

# Page configuration
st.set_page_config(
    page_title="Barista Performance Tracker",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .performance-good {
        color: #28a745;
        font-weight: bold;
    }
    .performance-average {
        color: #ffc107;
        font-weight: bold;
    }
    .performance-poor {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class DashboardManager:
    """Manages the dashboard state and data"""
    
    def __init__(self):
        self.tracker = None
        self.video_queue = queue.Queue()
        self.is_running = False
        self.session_data = {
            'start_time': None,
            'total_cups': 0,
            'barista_stats': {},
            'performance_history': []
        }
    
    def initialize_tracker(self, model_path: str = None):
        """Initialize the barista tracker"""
        try:
            self.tracker = BaristaPerformanceTracker(model_path=model_path)
            return True
        except Exception as e:
            st.error(f"Failed to initialize tracker: {str(e)}")
            return False
    
    def start_tracking(self, video_source):
        """Start tracking from video source"""
        if not self.tracker:
            st.error("Tracker not initialized")
            return
        
        self.is_running = True
        self.session_data['start_time'] = datetime.now()
        
        # Start video processing in a separate thread
        threading.Thread(
            target=self._process_video,
            args=(video_source,),
            daemon=True
        ).start()
    
    def stop_tracking(self):
        """Stop tracking"""
        self.is_running = False
    
    def _process_video(self, video_source):
        """Process video in background thread"""
        cap = cv2.VideoCapture(video_source)
        
        while self.is_running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame = self.tracker.process_frame(frame)
            
            # Update session data
            self._update_session_data()
            
            # Add to queue for display
            if self.video_queue.qsize() < 5:  # Limit queue size
                self.video_queue.put(processed_frame)
            
            time.sleep(0.033)  # ~30 FPS
        
        cap.release()
    
    def _update_session_data(self):
        """Update session data from tracker"""
        if self.tracker:
            self.session_data['total_cups'] = self.tracker.total_cups_served
            self.session_data['barista_stats'] = {
                str(k): {
                    'total_cups': v.total_cups,
                    'efficiency_score': v.efficiency_score,
                    'time_at_counter': v.time_at_counter,
                    'time_in_work_zone': v.time_in_work_zone,
                    'current_zone': v.current_zone
                }
                for k, v in self.tracker.barista_stats.items()
            }
    
    def get_latest_frame(self):
        """Get the latest processed frame"""
        try:
            return self.video_queue.get_nowait()
        except queue.Empty:
            return None

# Initialize dashboard manager
if 'dashboard_manager' not in st.session_state:
    st.session_state.dashboard_manager = DashboardManager()

dashboard = st.session_state.dashboard_manager

# Sidebar
st.sidebar.title("☕ Barista Performance Tracker")
st.sidebar.markdown("---")

# Model selection
st.sidebar.subheader("Model Configuration")
model_option = st.sidebar.selectbox(
    "Select Model",
    ["Pre-trained YOLOv8", "Custom Trained Model"]
)

model_path = None
if model_option == "Custom Trained Model":
    model_path = st.sidebar.text_input("Model Path", "best_barista_model.pt")
    if not os.path.exists(model_path):
        st.sidebar.warning("Model file not found")

# Video source selection
st.sidebar.subheader("Video Source")
video_source = st.sidebar.selectbox(
    "Select Video Source",
    ["Webcam", "Video File"]
)

video_input = None
if video_source == "Webcam":
    video_input = 0
else:
    uploaded_file = st.sidebar.file_uploader("Upload Video File", type=['mp4', 'avi', 'mov'])
    if uploaded_file:
        # Save uploaded file temporarily
        with open("temp_video.mp4", "wb") as f:
            f.write(uploaded_file.getbuffer())
        video_input = "temp_video.mp4"

# Control buttons
st.sidebar.markdown("---")
st.sidebar.subheader("Controls")

if st.sidebar.button("🚀 Start Tracking", type="primary"):
    if dashboard.initialize_tracker(model_path):
        dashboard.start_tracking(video_input)
        st.success("Tracking started!")

if st.sidebar.button("⏹️ Stop Tracking"):
    dashboard.stop_tracking()
    st.info("Tracking stopped!")

if st.sidebar.button("📊 Generate Report"):
    if dashboard.tracker:
        report = dashboard.tracker.generate_report()
        dashboard.tracker.save_report()
        st.success("Report generated and saved!")

# Main content
st.title("☕ Barista Performance Tracking Dashboard")
st.markdown("Real-time monitoring of barista efficiency and workflow")

# Create columns for layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Video Feed")
    
    # Video display
    video_placeholder = st.empty()
    
    # Get and display latest frame
    if dashboard.is_running:
        frame = dashboard.get_latest_frame()
        if frame is not None:
            # Convert BGR to RGB for display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
    else:
        video_placeholder.info("Click 'Start Tracking' to begin monitoring")

with col2:
    st.subheader("📊 Performance Metrics")
    
    # Session info
    if dashboard.session_data['start_time']:
        session_duration = datetime.now() - dashboard.session_data['start_time']
        st.metric("Session Duration", f"{session_duration.seconds // 60}m {session_duration.seconds % 60}s")
    
    st.metric("Total Cups Served", dashboard.session_data['total_cups'])
    
    # Barista performance
    if dashboard.session_data['barista_stats']:
        st.subheader("👥 Barista Performance")
        
        for barista_id, stats in dashboard.session_data['barista_stats'].items():
            with st.expander(f"Barista {barista_id}"):
                st.metric("Cups Served", stats['total_cups'])
                
                # Efficiency score with color coding
                efficiency = stats['efficiency_score']
                if efficiency >= 80:
                    efficiency_class = "performance-good"
                elif efficiency >= 60:
                    efficiency_class = "performance-average"
                else:
                    efficiency_class = "performance-poor"
                
                st.markdown(f"**Efficiency Score:** <span class='{efficiency_class}'>{efficiency:.1f}%</span>", 
                           unsafe_allow_html=True)
                
                st.metric("Current Zone", stats['current_zone'])
                
                # Time metrics
                time_counter = stats['time_at_counter'] / 60  # Convert to minutes
                time_work_zone = stats['time_in_work_zone'] / 60
                
                st.metric("Time at Counter", f"{time_counter:.1f}m")
                st.metric("Time in Work Zone", f"{time_work_zone:.1f}m")
                
                # Zone utilization
                if time_counter > 0:
                    utilization = (time_work_zone / time_counter) * 100
                    st.metric("Zone Utilization", f"{utilization:.1f}%")

# Analytics section
st.markdown("---")
st.subheader("📈 Performance Analytics")

if dashboard.session_data['barista_stats']:
    # Create performance DataFrame
    df_data = []
    for barista_id, stats in dashboard.session_data['barista_stats'].items():
        df_data.append({
            'Barista ID': barista_id,
            'Cups Served': stats['total_cups'],
            'Efficiency Score': stats['efficiency_score'],
            'Time at Counter (min)': stats['time_at_counter'] / 60,
            'Time in Work Zone (min)': stats['time_in_work_zone'] / 60,
            'Current Zone': stats['current_zone']
        })
    
    df = pd.DataFrame(df_data)
    
    # Performance charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Cups served chart
        fig_cups = px.bar(df, x='Barista ID', y='Cups Served', 
                         title="Cups Served by Barista",
                         color='Cups Served',
                         color_continuous_scale='Blues')
        st.plotly_chart(fig_cups, use_container_width=True)
    
    with col2:
        # Efficiency score chart
        fig_efficiency = px.bar(df, x='Barista ID', y='Efficiency Score',
                               title="Efficiency Score by Barista",
                               color='Efficiency Score',
                               color_continuous_scale='RdYlGn')
        st.plotly_chart(fig_efficiency, use_container_width=True)
    
    # Zone utilization chart
    df['Zone Utilization %'] = (df['Time in Work Zone (min)'] / df['Time at Counter (min)']) * 100
    df['Zone Utilization %'] = df['Zone Utilization %'].fillna(0)
    
    fig_zones = px.scatter(df, x='Time at Counter (min)', y='Zone Utilization %',
                          size='Cups Served', color='Efficiency Score',
                          hover_data=['Barista ID', 'Current Zone'],
                          title="Zone Utilization vs Time at Counter",
                          color_continuous_scale='RdYlGn')
    st.plotly_chart(fig_zones, use_container_width=True)
    
    # Performance summary table
    st.subheader("📋 Performance Summary")
    st.dataframe(df, use_container_width=True)

else:
    st.info("Start tracking to see performance analytics")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Barista Performance Tracking System | Powered by YOLOv8 & BoT-SORT</p>
</div>
""", unsafe_allow_html=True)
