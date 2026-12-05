#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.interpolate import griddata
import warnings

warnings.filterwarnings('ignore')

DATA_PATH = '/Users/shreyasthirumale/ARL/RF_Analysis/features/rf_gps_data_with_sensor.csv'
OUTPUT_DIR = '/Users/shreyasthirumale/ARL/RF_Analysis/visualizations/corrected_layered/'

print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows")

SENSOR_LAT = 38.26407416384063
SENSOR_LON = -76.77846493338856
print(f"\nSensor Location:")
print(f"  Latitude: {SENSOR_LAT:.8f}")
print(f"  Longitude: {SENSOR_LON:.8f}")

def create_layered_heatmap(lats, lons, values, title, output_filename, cmap='viridis'):
    fig, ax = plt.subplots(figsize=(14, 12))
    
    lat_min, lat_max = lats.min(), lats.max()
    lon_min, lon_max = lons.min(), lons.max()
    
    lat_pad = (lat_max - lat_min) * 0.05
    lon_pad = (lon_max - lon_min) * 0.05
    
    lat_grid = np.linspace(lat_min - lat_pad, lat_max + lat_pad, 200)
    lon_grid = np.linspace(lon_min - lon_pad, lon_max + lon_pad, 200)
    lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
    
    points = np.column_stack([lons, lats])
    interpolated = griddata(points, values, (lon_mesh, lat_mesh), method='cubic')
    
    im = ax.contourf(lon_mesh, lat_mesh, interpolated, levels=20, cmap=cmap, alpha=0.7)
    ax.contour(lon_mesh, lat_mesh, interpolated, levels=10, colors='black', alpha=0.1, linewidths=0.5)
    
    scatter = ax.scatter(lons, lats, c=values, s=50, cmap=cmap, 
                        edgecolors='black', linewidth=0.5, alpha=0.9, zorder=5)
    
    ax.plot(SENSOR_LON, SENSOR_LAT, 'r*', markersize=35, label='RF Sensor', 
           markeredgecolor='darkred', markeredgewidth=2, zorder=10)
    
    cbar = plt.colorbar(im, ax=ax, label='Value')
    
    ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    
    interpolation_patch = mpatches.Patch(color='#1f77b4', label='Interpolated RF Field', alpha=0.7)
    scatter_patch = mpatches.Patch(color='#ff7f0e', label='Drone Positions (measured)')
    sensor_patch = mpatches.Patch(color='red', label='RF Sensor Location')
    
    ax.legend(handles=[interpolation_patch, scatter_patch, sensor_patch], 
             loc='upper left', fontsize=11, framealpha=0.95)
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_filename}")
    plt.close()

print("\nGenerating heatmaps...")

lats = df['lat'].values
lons = df['lon'].values

print("1. Cluster Distribution...")
create_layered_heatmap(lats, lons, df['cluster'].values, 
                       'RF Cluster Distribution (Layered)', 
                       OUTPUT_DIR + 'heatmap_cluster_improved.png', cmap='tab10')

print("2. Power Distribution...")
create_layered_heatmap(lats, lons, df['power_dbm'].values, 
                       'RF Power Distribution (Layered, dBm)', 
                       OUTPUT_DIR + 'heatmap_power_improved.png', cmap='RdYlBu_r')

print("3. Zero-Crossing Rate...")
create_layered_heatmap(lats, lons, df['zcr'].values, 
                       'Zero-Crossing Rate Distribution (Layered)', 
                       OUTPUT_DIR + 'heatmap_zcr_improved.png', cmap='plasma')

print("4. Distance-to-Sensor...")
create_layered_heatmap(lats, lons, df['distance_to_sensor'].values, 
                       'Distance to RF Sensor Distribution (Layered)', 
                       OUTPUT_DIR + 'heatmap_distance_improved.png', cmap='cool')

print("\nComplete!")
