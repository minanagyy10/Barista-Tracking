"""
Advanced Analytics and Reporting for Barista Performance Tracking
Generates detailed reports, visualizations, and insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import os

class BaristaAnalytics:
    """Advanced analytics for barista performance data"""
    
    def __init__(self, data_file: str = None):
        self.data_file = data_file
        self.performance_data = None
        self.insights = {}
        
        if data_file and os.path.exists(data_file):
            self.load_data(data_file)
    
    def load_data(self, data_file: str):
        """Load performance data from JSON file"""
        with open(data_file, 'r') as f:
            self.performance_data = json.load(f)
        print(f"Loaded performance data from {data_file}")
    
    def generate_insights(self) -> Dict:
        """Generate comprehensive performance insights"""
        if not self.performance_data:
            return {"error": "No performance data available"}
        
        insights = {
            'session_summary': self._analyze_session_summary(),
            'barista_rankings': self._rank_baristas(),
            'efficiency_analysis': self._analyze_efficiency(),
            'workflow_analysis': self._analyze_workflow(),
            'recommendations': self._generate_recommendations()
        }
        
        self.insights = insights
        return insights
    
    def _analyze_session_summary(self) -> Dict:
        """Analyze overall session performance"""
        session_info = self.performance_data['session_info']
        barista_performance = self.performance_data['barista_performance']
        
        total_baristas = len(barista_performance)
        total_cups = session_info['total_cups_served']
        duration_hours = session_info['duration_minutes'] / 60
        
        # Calculate metrics
        cups_per_hour = session_info['average_cups_per_hour']
        cups_per_barista = total_cups / max(total_baristas, 1)
        
        # Efficiency distribution
        efficiency_scores = [stats['efficiency_score'] for stats in barista_performance.values()]
        avg_efficiency = np.mean(efficiency_scores) if efficiency_scores else 0
        efficiency_std = np.std(efficiency_scores) if efficiency_scores else 0
        
        return {
            'total_baristas': total_baristas,
            'total_cups_served': total_cups,
            'session_duration_hours': duration_hours,
            'cups_per_hour': cups_per_hour,
            'cups_per_barista': cups_per_barista,
            'average_efficiency': avg_efficiency,
            'efficiency_std': efficiency_std,
            'efficiency_range': {
                'min': min(efficiency_scores) if efficiency_scores else 0,
                'max': max(efficiency_scores) if efficiency_scores else 0
            }
        }
    
    def _rank_baristas(self) -> List[Dict]:
        """Rank baristas by performance metrics"""
        barista_performance = self.performance_data['barista_performance']
        
        rankings = []
        for barista_id, stats in barista_performance.items():
            # Calculate composite score
            cups_score = stats['total_cups'] * 0.3
            efficiency_score = stats['efficiency_score'] * 0.4
            zone_utilization = stats['zone_utilization'] * 0.3
            
            composite_score = cups_score + efficiency_score + zone_utilization
            
            rankings.append({
                'barista_id': barista_id,
                'total_cups': stats['total_cups'],
                'efficiency_score': stats['efficiency_score'],
                'cups_per_hour': stats['cups_per_hour'],
                'zone_utilization': stats['zone_utilization'],
                'composite_score': composite_score
            })
        
        # Sort by composite score
        rankings.sort(key=lambda x: x['composite_score'], reverse=True)
        
        # Add rank
        for i, ranking in enumerate(rankings):
            ranking['rank'] = i + 1
        
        return rankings
    
    def _analyze_efficiency(self) -> Dict:
        """Analyze efficiency patterns and trends"""
        barista_performance = self.performance_data['barista_performance']
        
        efficiency_scores = [stats['efficiency_score'] for stats in barista_performance.values()]
        cups_per_hour = [stats['cups_per_hour'] for stats in barista_performance.values()]
        zone_utilization = [stats['zone_utilization'] for stats in barista_performance.values()]
        
        # Statistical analysis
        efficiency_stats = {
            'mean': np.mean(efficiency_scores),
            'median': np.median(efficiency_scores),
            'std': np.std(efficiency_scores),
            'q1': np.percentile(efficiency_scores, 25),
            'q3': np.percentile(efficiency_scores, 75)
        }
        
        # Performance categories
        high_performers = [s for s in efficiency_scores if s >= 80]
        average_performers = [s for s in efficiency_scores if 60 <= s < 80]
        low_performers = [s for s in efficiency_scores if s < 60]
        
        return {
            'statistics': efficiency_stats,
            'distribution': {
                'high_performers': len(high_performers),
                'average_performers': len(average_performers),
                'low_performers': len(low_performers)
            },
            'correlations': {
                'efficiency_vs_cups': np.corrcoef(efficiency_scores, cups_per_hour)[0, 1],
                'efficiency_vs_zone_utilization': np.corrcoef(efficiency_scores, zone_utilization)[0, 1]
            }
        }
    
    def _analyze_workflow(self) -> Dict:
        """Analyze workflow patterns and bottlenecks"""
        barista_performance = self.performance_data['barista_performance']
        
        # Zone utilization analysis
        zone_stats = {}
        for barista_id, stats in barista_performance.items():
            zone = stats.get('current_zone', 'unknown')
            if zone not in zone_stats:
                zone_stats[zone] = {
                    'baristas': 0,
                    'total_time': 0,
                    'total_cups': 0
                }
            zone_stats[zone]['baristas'] += 1
            zone_stats[zone]['total_time'] += stats['time_in_work_zone_minutes']
            zone_stats[zone]['total_cups'] += stats['total_cups']
        
        # Calculate zone efficiency
        for zone, stats in zone_stats.items():
            if stats['total_time'] > 0:
                stats['cups_per_minute'] = stats['total_cups'] / stats['total_time']
            else:
                stats['cups_per_minute'] = 0
        
        return {
            'zone_utilization': zone_stats,
            'bottlenecks': self._identify_bottlenecks(zone_stats),
            'workflow_recommendations': self._workflow_recommendations(zone_stats)
        }
    
    def _identify_bottlenecks(self, zone_stats: Dict) -> List[str]:
        """Identify workflow bottlenecks"""
        bottlenecks = []
        
        for zone, stats in zone_stats.items():
            if stats['cups_per_minute'] < 0.1:  # Less than 1 cup per 10 minutes
                bottlenecks.append(f"Low productivity in {zone}")
            
            if stats['baristas'] > 3 and stats['cups_per_minute'] < 0.2:
                bottlenecks.append(f"Overcrowding in {zone}")
        
        return bottlenecks
    
    def _workflow_recommendations(self, zone_stats: Dict) -> List[str]:
        """Generate workflow recommendations"""
        recommendations = []
        
        # Find most and least efficient zones
        zone_efficiency = {zone: stats['cups_per_minute'] for zone, stats in zone_stats.items()}
        most_efficient = max(zone_efficiency, key=zone_efficiency.get)
        least_efficient = min(zone_efficiency, key=zone_efficiency.get)
        
        if zone_efficiency[most_efficient] > zone_efficiency[least_efficient] * 2:
            recommendations.append(f"Consider redistributing staff from {least_efficient} to {most_efficient}")
        
        # Staffing recommendations
        total_baristas = sum(stats['baristas'] for stats in zone_stats.values())
        if total_baristas > 0:
            avg_cups_per_barista = sum(stats['total_cups'] for stats in zone_stats.values()) / total_baristas
            if avg_cups_per_barista < 5:
                recommendations.append("Consider additional training for staff efficiency")
        
        return recommendations
    
    def _generate_recommendations(self) -> List[str]:
        """Generate overall performance recommendations"""
        recommendations = []
        
        if not self.insights:
            return recommendations
        
        # Efficiency recommendations
        avg_efficiency = self.insights['session_summary']['average_efficiency']
        if avg_efficiency < 70:
            recommendations.append("Overall efficiency is below target. Consider staff training programs.")
        elif avg_efficiency > 90:
            recommendations.append("Excellent efficiency! Consider documenting best practices.")
        
        # Workflow recommendations
        if 'workflow_analysis' in self.insights:
            recommendations.extend(self.insights['workflow_analysis']['workflow_recommendations'])
        
        # Staffing recommendations
        total_baristas = self.insights['session_summary']['total_baristas']
        cups_per_hour = self.insights['session_summary']['cups_per_hour']
        
        if cups_per_hour / total_baristas < 10:  # Less than 10 cups per barista per hour
            recommendations.append("Consider optimizing staff allocation or workflow processes")
        
        return recommendations
    
    def create_visualizations(self, output_dir: str = "analytics_output"):
        """Create comprehensive visualizations"""
        if not self.performance_data:
            print("No performance data available for visualization")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate insights first
        if not self.insights:
            self.generate_insights()
        
        # 1. Performance Overview Dashboard
        self._create_performance_dashboard(output_dir)
        
        # 2. Efficiency Analysis
        self._create_efficiency_analysis(output_dir)
        
        # 3. Workflow Analysis
        self._create_workflow_analysis(output_dir)
        
        # 4. Comparative Analysis
        self._create_comparative_analysis(output_dir)
        
        print(f"Visualizations saved to {output_dir}")
    
    def _create_performance_dashboard(self, output_dir: str):
        """Create performance overview dashboard"""
        session_summary = self.insights['session_summary']
        barista_rankings = self.insights['barista_rankings']
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Cups Served by Barista', 'Efficiency Scores', 
                          'Zone Utilization', 'Performance Ranking'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # Cups served chart
        barista_ids = [r['barista_id'] for r in barista_rankings]
        cups_served = [r['total_cups'] for r in barista_rankings]
        
        fig.add_trace(
            go.Bar(x=barista_ids, y=cups_served, name='Cups Served'),
            row=1, col=1
        )
        
        # Efficiency scores
        efficiency_scores = [r['efficiency_score'] for r in barista_rankings]
        
        fig.add_trace(
            go.Bar(x=barista_ids, y=efficiency_scores, name='Efficiency Score'),
            row=1, col=2
        )
        
        # Zone utilization scatter
        zone_utilization = [r['zone_utilization'] for r in barista_rankings]
        
        fig.add_trace(
            go.Scatter(x=barista_ids, y=zone_utilization, mode='markers',
                      name='Zone Utilization', marker=dict(size=10)),
            row=2, col=1
        )
        
        # Performance ranking
        composite_scores = [r['composite_score'] for r in barista_rankings]
        
        fig.add_trace(
            go.Bar(x=barista_ids, y=composite_scores, name='Composite Score'),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Barista Performance Dashboard",
            height=800,
            showlegend=True
        )
        
        fig.write_html(f"{output_dir}/performance_dashboard.html")
    
    def _create_efficiency_analysis(self, output_dir: str):
        """Create efficiency analysis visualizations"""
        efficiency_analysis = self.insights['efficiency_analysis']
        barista_rankings = self.insights['barista_rankings']
        
        # Efficiency distribution
        fig = px.histogram(
            x=[r['efficiency_score'] for r in barista_rankings],
            nbins=10,
            title="Efficiency Score Distribution",
            labels={'x': 'Efficiency Score', 'y': 'Count'}
        )
        fig.write_html(f"{output_dir}/efficiency_distribution.html")
        
        # Efficiency vs Performance correlation
        fig = px.scatter(
            x=[r['efficiency_score'] for r in barista_rankings],
            y=[r['total_cups'] for r in barista_rankings],
            title="Efficiency Score vs Cups Served",
            labels={'x': 'Efficiency Score', 'y': 'Total Cups Served'},
            trendline="ols"
        )
        fig.write_html(f"{output_dir}/efficiency_vs_performance.html")
    
    def _create_workflow_analysis(self, output_dir: str):
        """Create workflow analysis visualizations"""
        workflow_analysis = self.insights['workflow_analysis']
        zone_stats = workflow_analysis['zone_utilization']
        
        # Zone efficiency chart
        zones = list(zone_stats.keys())
        cups_per_minute = [zone_stats[zone]['cups_per_minute'] for zone in zones]
        
        fig = px.bar(
            x=zones,
            y=cups_per_minute,
            title="Zone Efficiency (Cups per Minute)",
            labels={'x': 'Zone', 'y': 'Cups per Minute'}
        )
        fig.write_html(f"{output_dir}/zone_efficiency.html")
        
        # Zone utilization heatmap
        barista_performance = self.performance_data['barista_performance']
        
        # Create zone utilization matrix
        zone_matrix = []
        barista_ids = []
        
        for barista_id, stats in barista_performance.items():
            barista_ids.append(barista_id)
            zone_time = stats.get('time_in_work_zone_minutes', 0)
            total_time = stats.get('time_at_counter_minutes', 1)
            utilization = (zone_time / total_time) * 100 if total_time > 0 else 0
            zone_matrix.append([utilization])
        
        fig = px.imshow(
            zone_matrix,
            x=['Zone Utilization %'],
            y=barista_ids,
            title="Zone Utilization by Barista",
            color_continuous_scale='RdYlGn'
        )
        fig.write_html(f"{output_dir}/zone_utilization_heatmap.html")
    
    def _create_comparative_analysis(self, output_dir: str):
        """Create comparative analysis visualizations"""
        barista_rankings = self.insights['barista_rankings']
        
        # Performance radar chart
        categories = ['Cups Served', 'Efficiency Score', 'Cups per Hour', 'Zone Utilization']
        
        fig = go.Figure()
        
        for ranking in barista_rankings[:3]:  # Top 3 baristas
            values = [
                ranking['total_cups'],
                ranking['efficiency_score'],
                ranking['cups_per_hour'],
                ranking['zone_utilization']
            ]
            
            # Normalize values to 0-100 scale
            normalized_values = [
                min(values[0] * 2, 100),  # Cups served (scale factor 2)
                values[1],  # Efficiency score (already 0-100)
                min(values[2] * 5, 100),  # Cups per hour (scale factor 5)
                values[3]  # Zone utilization (already 0-100)
            ]
            
            fig.add_trace(go.Scatterpolar(
                r=normalized_values,
                theta=categories,
                fill='toself',
                name=f"Barista {ranking['barista_id']}"
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )),
            title="Performance Comparison (Top 3 Baristas)"
        )
        
        fig.write_html(f"{output_dir}/performance_comparison.html")
    
    def export_report(self, output_file: str = "barista_analytics_report.html"):
        """Export comprehensive analytics report"""
        if not self.insights:
            self.generate_insights()
        
        # Create HTML report
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Barista Performance Analytics Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f0f2f6; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 30px 0; }}
                .metric {{ display: inline-block; margin: 10px; padding: 15px; background-color: #e8f4fd; border-radius: 5px; }}
                .recommendation {{ background-color: #fff3cd; padding: 15px; border-left: 4px solid #ffc107; margin: 10px 0; }}
                .bottleneck {{ background-color: #f8d7da; padding: 15px; border-left: 4px solid #dc3545; margin: 10px 0; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>☕ Barista Performance Analytics Report</h1>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="section">
                <h2>📊 Session Summary</h2>
                <div class="metric">Total Baristas: {self.insights['session_summary']['total_baristas']}</div>
                <div class="metric">Total Cups Served: {self.insights['session_summary']['total_cups_served']}</div>
                <div class="metric">Session Duration: {self.insights['session_summary']['session_duration_hours']:.1f} hours</div>
                <div class="metric">Cups per Hour: {self.insights['session_summary']['cups_per_hour']:.1f}</div>
                <div class="metric">Average Efficiency: {self.insights['session_summary']['average_efficiency']:.1f}%</div>
            </div>
            
            <div class="section">
                <h2>🏆 Barista Rankings</h2>
                <table>
                    <tr><th>Rank</th><th>Barista ID</th><th>Cups Served</th><th>Efficiency Score</th><th>Cups per Hour</th><th>Zone Utilization</th></tr>
        """
        
        for ranking in self.insights['barista_rankings']:
            html_content += f"""
                    <tr>
                        <td>{ranking['rank']}</td>
                        <td>{ranking['barista_id']}</td>
                        <td>{ranking['total_cups']}</td>
                        <td>{ranking['efficiency_score']:.1f}%</td>
                        <td>{ranking['cups_per_hour']:.1f}</td>
                        <td>{ranking['zone_utilization']:.1f}%</td>
                    </tr>
            """
        
        html_content += """
                </table>
            </div>
            
            <div class="section">
                <h2>🔍 Efficiency Analysis</h2>
                <div class="metric">Mean Efficiency: {:.1f}%</div>
                <div class="metric">Median Efficiency: {:.1f}%</div>
                <div class="metric">Standard Deviation: {:.1f}</div>
                <div class="metric">High Performers: {}</div>
                <div class="metric">Average Performers: {}</div>
                <div class="metric">Low Performers: {}</div>
            </div>
        """.format(
            self.insights['efficiency_analysis']['statistics']['mean'],
            self.insights['efficiency_analysis']['statistics']['median'],
            self.insights['efficiency_analysis']['statistics']['std'],
            self.insights['efficiency_analysis']['distribution']['high_performers'],
            self.insights['efficiency_analysis']['distribution']['average_performers'],
            self.insights['efficiency_analysis']['distribution']['low_performers']
        )
        
        # Add bottlenecks
        if self.insights['workflow_analysis']['bottlenecks']:
            html_content += """
            <div class="section">
                <h2>⚠️ Identified Bottlenecks</h2>
            """
            for bottleneck in self.insights['workflow_analysis']['bottlenecks']:
                html_content += f'<div class="bottleneck">{bottleneck}</div>'
            html_content += "</div>"
        
        # Add recommendations
        if self.insights['recommendations']:
            html_content += """
            <div class="section">
                <h2>💡 Recommendations</h2>
            """
            for recommendation in self.insights['recommendations']:
                html_content += f'<div class="recommendation">{recommendation}</div>'
            html_content += "</div>"
        
        html_content += """
        </body>
        </html>
        """
        
        with open(output_file, 'w') as f:
            f.write(html_content)
        
        print(f"Analytics report exported to {output_file}")
        return output_file

def main():
    """Main function for analytics"""
    # Example usage
    analytics = BaristaAnalytics()
    
    # Generate sample data for demonstration
    sample_data = {
        "session_info": {
            "duration_minutes": 120,
            "total_cups_served": 45,
            "average_cups_per_hour": 22.5
        },
        "barista_performance": {
            "barista_1": {
                "total_cups": 15,
                "time_at_counter_minutes": 60,
                "time_in_work_zone_minutes": 50,
                "efficiency_score": 85.0,
                "cups_per_hour": 15.0,
                "zone_utilization": 83.3
            },
            "barista_2": {
                "total_cups": 18,
                "time_at_counter_minutes": 60,
                "time_in_work_zone_minutes": 45,
                "efficiency_score": 78.0,
                "cups_per_hour": 18.0,
                "zone_utilization": 75.0
            },
            "barista_3": {
                "total_cups": 12,
                "time_at_counter_minutes": 60,
                "time_in_work_zone_minutes": 40,
                "efficiency_score": 65.0,
                "cups_per_hour": 12.0,
                "zone_utilization": 66.7
            }
        }
    }
    
    # Save sample data
    with open("sample_performance_data.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    # Load and analyze
    analytics = BaristaAnalytics("sample_performance_data.json")
    insights = analytics.generate_insights()
    
    print("=== Barista Performance Analytics ===")
    print(json.dumps(insights, indent=2))
    
    # Create visualizations
    analytics.create_visualizations()
    
    # Export report
    analytics.export_report()

if __name__ == "__main__":
    main()
