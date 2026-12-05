#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.interpolate import griddata
import warnings

warnings.filterwarnings('ignore')

DATA_PATH = '/Users/shreyasthirumale/ARL/RF_Analysis/features/rf_gps_data_with_sensor.csv'
OUTPUT_DIR = '/Users/shreyasthirumale/ARL/RF_Analysis/visualizations/interpolations_only/'

print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows")

SENSOR_LAT = 38.26407416384063
SENSOR_LON = -76.77846493338856

def create_interpolation_only_heatmap(lats, lons, values, title, output_filename, cmap='viridis', value_label='Value'):
    fig, ax = plt.subplots(figsize=(14, 12))
    
    lat_min, lat_max = lats.min(), lats.max()
    lon_min, lon_max = lons.min(), lons.max()
    
    lat_pad = (lat_max - lat_min) * 0.05
    lon_pad = (lon_max - lon_min) * 0.05
    
    lat_grid = np.linspace(lat_min - lat_pad, lat_max + lat_pad, 250)
    lon_grid = np.linspace(lon_min - lon_pad, lon_max + lon_pad, 250)
    lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
    
    points = np.column_stack([lons, lats])
    interpolated = griddata(points, values, (lon_mesh, lat_mesh), method='cubic')
    
    im = ax.contourf(lon_mesh, lat_mesh, interpolated, levels=25, cmap=cmap, alpha=0.95)
    contours = ax.contour(lon_mesh, lat_mesh, interpolated, levels=12, colors='black', alpha=0.15, linewidths=0.7)
    ax.clabel(contours, inline=True, fontsize=8, fmt='%.1f')
    
    ax.plot(SENSOR_LON, SENSOR_LAT, 'r*', markersize=40, label='RF Sensor', 
           markeredgecolor='darkred', markeredgewidth=2.5, zorder=10)
    
    cbar = plt.colorbar(im, ax=ax, label=value_label, pad=0.02)
    cbar.ax.tick_params(labelsize=10)
    
    ax.set_xlabel('Longitude (°W)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude (°N)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.25, linestyle='--')
    
    sensor_patch = mpatches.Patch(color='red', label='RF Sensor Location')
    ax.legend(handles=[sensor_patch], loc='upper left', fontsize=12, framealpha=0.95)
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_filename}")
    plt.close()

print("\nGenerating interpolations...")

lats = df['lat'].values
lons = df['lon'].values

print("1. Cluster Interpolation...")
create_interpolation_only_heatmap(lats, lons, df['cluster'].values, 
                       'RF Cluster Distribution - Interpolated Field', 
                       OUTPUT_DIR + 'cluster_interpolation_only.png', 
                       cmap='tab10', value_label='Cluster ID')

print("2. Power Interpolation...")
create_interpolation_only_heatmap(lats, lons, df['power_dbm'].values, 
                       'RF Power Distribution - Interpolated Field (dBm)', 
                       OUTPUT_DIR + 'power_interpolation_only.png', 
                       cmap='RdYlBu_r', value_label='Power (dBm)')

print("3. ZCR Interpolation...")
create_interpolation_only_heatmap(lats, lons, df['zcr'].values, 
                       'Zero-Crossing Rate - Interpolated Field', 
                       OUTPUT_DIR + 'zcr_interpolation_only.png', 
                       cmap='plasma', value_label='ZCR')

print("4. Distance Interpolation...")
create_interpolation_only_heatmap(lats, lons, df['distance_to_sensor'].values, 
                       'Distance to RF Sensor - Interpolated Field (Meters)', 
                       OUTPUT_DIR + 'distance_interpolation_only.png', 
                       cmap='cool', value_label='Distance (m)')

print("5. Path Loss Residual Interpolation...")
create_interpolation_only_heatmap(lats, lons, df['path_loss_residual'].values, 
                       'Path Loss Residual - Interpolated Field (dB)', 
                       OUTPUT_DIR + 'path_loss_residual_interpolation_only.png', 
                       cmap='RdBu_r', value_label='Path Loss Residual (dB)')

print("\nComplete!")
