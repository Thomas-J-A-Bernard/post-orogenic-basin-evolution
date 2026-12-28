"""
Created on Thu Feb 25 10:34:45 2021
@author: thomas
"""

import xsimlab as xs
import xarray
import fastscape
import datetime
import sys
import numpy as np
from tqdm import tqdm
from time import perf_counter
import pyvista as pv
pv.set_jupyter_backend('none')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as lines
from matplotlib import colors
import matplotlib.ticker as ticker
from scipy.signal import savgol_filter

# print fastcape, xarray and xsimlab version
print('xarray version: ', xarray.__version__)
print('xsimlab version: ', xs.__version__)
print('fastscape version: ', fastscape.__version__)

# sys.exit('...')

#%%=========================================================================%%#

def make_rgb_transparent(rgb, bg_rgb, alpha):
    return [alpha * c1 + (1 - alpha) * c2
            for (c1, c2) in zip(rgb, bg_rgb)]

#%%=========================================================================%%#

# import model and processes
from fastscape.models import bootstrap_model
from fastscape.processes import (BlockUplift,
                                 SurfaceAfterTectonics,
                                 MultipleFlowRouter,
                                 DrainageArea,
                                 DifferentialStreamPowerChannelTD,
                                 DifferentialLinearDiffusion,
                                 TerrainDerivatives,
                                 FlatSurface,
                                 NoErosionHistory,
                                 Bedrock,
                                 BareRockSurface,
                                 UniformSedimentLayer,
                                 Sea,
                                 MarineSedimentTransport,
                                 Flexure,
                                 StratigraphicHorizons,
                                 TotalErosion)
from fastscape_custom_functions import (VariableTwoBlockUplift)

# build the landscape model
landscape_model = bootstrap_model.update_processes({
    'uplift': BlockUplift,
    'var_uplift': VariableTwoBlockUplift,
    'surf2erode': SurfaceAfterTectonics,
    'flow': MultipleFlowRouter,
    'drainage': DrainageArea,
    'spl': DifferentialStreamPowerChannelTD,
    'diffusion': DifferentialLinearDiffusion,
    'terrain': TerrainDerivatives,
    'init_topography': FlatSurface,
    'init_erosion': NoErosionHistory,
    'bedrock': Bedrock,
    'init_bedrock': BareRockSurface,
    'active_layer': UniformSedimentLayer,
    'sea': Sea,
    'marine': MarineSedimentTransport,
    'flexure': Flexure,
    'strati': StratigraphicHorizons,
    'erosion': TotalErosion})

#%%=========================================================================%%#

# define space
shape_x = 101
shape_y = 101
length_x = 4e5
length_y = 4e5
x_position = 75

# define uplift
uplift_rate = 1.5e-4
U = np.zeros((1201))
U[0:800] = uplift_rate
U_update = uplift_rate
for u in range(800, 825):
    U[u] = U_update - (uplift_rate-0)/(825-800)
    U_update = U[u]
    
# define parameter of the landscape model
in_ds = xs.create_setup(
    model=landscape_model,
    clocks={
        'time': np.arange(0, 60e6+5e4, 5e4),
        'out': np.arange(0, 60e6+2e5, 2e5),
    },
    master_clock='time',
    input_vars={
        'grid__shape': ('shape_yx', [shape_x, shape_y]),
        'grid__length': ('shape_yx', [length_x, length_y]),
        'boundary__status': ('border', ['fixed_value', 'core', 'looped', 'looped']),
        'var_uplift':{
                'x_position': x_position,
                'uplift_rate_left': 0.0,
                'uplift_rate_right': ('time', U),
                'gradient_left': 1.0,
                'gradient_right': 0.7
        },
        'flow__slope_exp': 1.,
        'spl': {
            'k_coef_bedrock': 1.0e-6,
            'k_coef_soil': 5.0e-6,
            'g_coef_bedrock': 1.,
            'g_coef_soil': 1.,
            'area_exp': 0.44,
            'slope_exp': 1.0
        },
        'diffusion': {
            'diffusivity_bedrock': 0.1,
            'diffusivity_soil': 0.1
        },
        'sea__level': 0.,
        'marine': {
            'ss_ratio_land': 0.5,
            'porosity_sand': 0.,
            'porosity_silt': 0.,
            'e_depth_sand': 1e3,
            'e_depth_silt': 1e3,
            'diffusivity_sand': 5e2,
            'diffusivity_silt': 2.5e2,
            'layer_depth': 1e2,        
        },
        'flexure': {
            'lithos_density': 2700.,
            'asthen_density': 3300.,
            'e_thickness': 22e3
        },
        'strati': {
            'freeze_time': ('horizon', np.arange(0, 60e6+2e6, 2e6))
        }
    },
    output_vars={
        'out': ['topography__elevation',
                'strati__elevation',
                'active_layer__thickness',
                # 'marine__erosion',
                # 'spl__erosion',
                'erosion__height',
                # 'erosion__cumulative_height',
                'erosion__rate'],
        None: ['boundary__border',
               'grid__x',
               'grid__y'],
    }
)

# sys.exit('...')

#%%=========================================================================%%#
# ------------------------------ RUN SINGLE MODEL ----------------------------#

start_time = datetime.datetime.now()

with xs.monitoring.ProgressBar():
    out_ds = in_ds.xsimlab.run(model=landscape_model)
out_ds = out_ds.set_index(x='grid__x', y='grid__y', horizon='strati__freeze_time')

end_time = datetime.datetime.now()
print('Model duration time: {}'.format(end_time-start_time))

sys.exit('...')

#%%=========================================================================%%#
# ----------------------- RANGE AND BASIN ELEVATION --------------------------#

fig = plt.figure(figsize=(7.125, 5))
ax1 = fig.add_subplot(211)
ax2 = fig.add_subplot(212)

range_mean_elevation = np.mean(out_ds.sel().topography__elevation[:,:,x_position+1:shape_x], axis=(1,2))
range_std_elevation = np.std(out_ds.sel().topography__elevation[:,:,x_position+1:shape_x], axis=(1,2))
range_max_elevation = np.max(out_ds.sel().topography__elevation[:,:,x_position+1:shape_x], axis=(1,2))
range_min_elevation = np.min(out_ds.sel().topography__elevation[:,:,x_position+1:shape_x], axis=(1,2))

basin_mean_elevation = np.mean(out_ds.sel().topography__elevation[:,:,0:x_position-1], axis=(1,2))
basin_std_elevation = np.std(out_ds.sel().topography__elevation[:,:,0:x_position-1], axis=(1,2))
basin_max_elevation = np.max(out_ds.sel().topography__elevation[:,:,0:x_position-1], axis=(1,2))
basin_min_elevation = np.min(out_ds.sel().topography__elevation[:,:,0:x_position-1], axis=(1,2))

ax1.plot(range_mean_elevation, color='darkred', zorder=3)
ax1.plot(range_max_elevation, color='indianred', zorder=2)
ax1.plot(range_min_elevation, color='indianred', zorder=2)
ax1.fill_between(np.arange(0,301), range_min_elevation, range_max_elevation, color='indianred', alpha=0.33, zorder=1)

ax2.plot(basin_mean_elevation, color='darkslategrey', zorder=3)
ax2.plot(basin_max_elevation, color='steelblue', zorder=2)
ax2.plot(basin_min_elevation, color='steelblue', zorder=2)
ax2.fill_between(np.arange(0,301), basin_min_elevation, basin_max_elevation, color='steelblue', alpha=0.33, zorder=1)

ax1.axvline(x=200, ls='--', color='k', lw=1.0)
ax2.axvline(x=200, ls='--', color='k', lw=1.0)
ax1.text(x=0.33, y=1.1, s='Syn-Orogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)
ax1.text(x=0.84, y=1.1, s='Post-Orogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)

ax1.axis([0, 300, 0, ax1.axis()[3]])
ax1.set_xticklabels([])
ax1.set_ylabel('Range elevation (m)')

ax2.axis([0, 300, ax2.axis()[2], ax2.axis()[3]])
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x*2e5/1e6))
ax2.xaxis.set_major_formatter(ticks_x)
ax2.set_xlabel('Time (Myrs)')
ax2.set_ylabel('Basin elevation (m)')

fig.subplots_adjust(top=0.9, bottom=0.125, left=0.1, right=0.95, wspace=0.2)

# fig.savefig('figure_range+basin_mean_elevation.png', dpi=720)
# fig.savefig('figure_range+basin_mean_elevation.pdf', dpi=720)

#%%=========================================================================%%#
# -------------- EROSION AND DEPOSITION PATTERN OF FORELAND BASIN ----------- #

fig = plt.figure(figsize=(7.0,8.0))
spec = fig.add_gridspec(6, 3, width_ratios = [1,1,1], height_ratios = [0.0,1,4,0.0,1,4], wspace=0.25)

time = 40e6
time_step = 4e6
mean_erosion_rate = np.zeros(150)
vmin = -0.00005
vmax = 0.00005
norm = mcolors.TwoSlopeNorm(vmin=vmin, vmax=vmax, vcenter=0)

time1 = time
time2 = time

for i in range(6):
    for j in range(3):
        if (i==1 or i==4):
            
            ax = fig.add_subplot(spec[i,j])
        
            erosion_rate = out_ds.sel(out=time1).erosion__rate[:,0:x_position]
            mean_erosion_rate = np.zeros(x_position)
            for k in range(0, x_position):     
                mean_erosion_rate[k] = np.mean(erosion_rate[:,k])
        
            P2 = ax.plot(np.zeros(x_position), color='k', ls='--')
            P1 = ax.plot(mean_erosion_rate, color='k')
            ax.fill_between(np.arange(0,x_position), mean_erosion_rate, where=(mean_erosion_rate<0), color='steelblue', alpha=0.66)
            ax.fill_between(np.arange(0,x_position), mean_erosion_rate, where=(mean_erosion_rate>0), color='indianred', alpha=0.66)
        
            ax.axis([0, x_position-1, ax.axis()[2], ax.axis()[3]])
            ax.set_xticklabels([])
            ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(y*1e6))
            ax.yaxis.set_major_formatter(ticks_y)
            
            ax.set_title('Time: '+str(time1/1e6)+' Myrs', size=10)            
            
            time1 = time1 + time_step
            
        if (i==2 or i==5):
            
            ax = fig.add_subplot(spec[i,j])
            
            erosion_rate = out_ds.sel(out=time2).erosion__rate[:,0:x_position]
            E1 = ax.imshow(erosion_rate, cmap='RdBu_r', norm=norm)
            ticks_x = ticker.FuncFormatter(lambda x, pos: f'{x*length_x/(shape_x-1)*1e-3:g}')
            ax.xaxis.set_major_formatter(ticks_x)
            ticks_y = ticker.FuncFormatter(lambda y, pos: f'{y*length_y/(shape_y-1)*1e-3:g}')
            ax.yaxis.set_major_formatter(ticks_y)
            
            if i==2:
                ax.set_xticklabels([])
            if i==5:
                ax.set_xlabel('Distance (km)')
            if j==0:
                ax.set_ylabel('Distance (km)')
            
            time2 = time2 + time_step

fig.subplots_adjust(top=0.975, bottom=0.155, left=0.1, right=0.95)   

cax = fig.add_axes([0.1, 0.07, 0.85, 0.020])
CB = fig.colorbar(E1, label='Erosion (m.Myrs$^{-1}$)', cax=cax, orientation='horizontal')
labels = np.around(CB.get_ticks()*1e6)
CB.ax.set_xticklabels(labels)

# fig.savefig('figure_basin_erosion+deposition_high-time-resolution.png', dpi=720)
# fig.savefig('figure_basin_erosion+deposition_high-time-resolution.pdf', dpi=720)

#%%=========================================================================%%#
# ----------- TRANSVERSALE ELEVATION AND FLEXURE OF FORELAND BASIN ---------- #

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7, 3.33))

time = 40e6
time_step = 4e6

# Define spatial extent of the basin
y_min = int(0.30 * (shape_y - 1))
y_max = int(0.70 * (shape_y - 1))

# Grid spacing (m)
dx = length_x / (shape_x - 1)

# Distance along the basin (km)
x = np.arange(x_position) * dx * 1e-3

for j, ax in enumerate(axes.flat):

    # Extract basin elevation and flexure
    elevation = out_ds.sel(out=time).topography__elevation[y_min:y_max, 0:x_position]
    flexure = out_ds.sel(out=time, horizon=0e6).strati__elevation[y_min:y_max, 0:x_position]

    # Calculate mean and standard deviation
    basin_mean_t_elevation = np.mean(elevation, axis=0)
    basin_std_t_elevation = np.std(elevation, axis=0)
    basin_mean_t_flexure = np.mean(flexure, axis=0)
    basin_std_t_flexure = np.std(flexure, axis=0)

    # Basin elevation
    ax.plot(x, basin_mean_t_elevation, color='darkslategray', zorder=8)
    ax.plot(x, basin_mean_t_elevation + 2*basin_std_t_elevation, color='steelblue', zorder=7)
    ax.plot(x, basin_mean_t_elevation - 2*basin_std_t_elevation, color='steelblue', zorder=6)
    ax.fill_between(x, basin_mean_t_elevation + 2*basin_std_t_elevation, basin_mean_t_elevation - 2*basin_std_t_elevation, color='steelblue', alpha=0.33, zorder=5)

    # Basin flexure
    ax2 = ax.twinx()
    ax2.plot(x, basin_mean_t_flexure, color='darkred', zorder=4)
    ax2.plot(x, basin_mean_t_flexure + 2*basin_std_t_flexure, color='indianred', zorder=3)
    ax2.plot(x, basin_mean_t_flexure - 2*basin_std_t_flexure, color='indianred', zorder=2)
    ax2.fill_between(x,basin_mean_t_flexure + 2*basin_std_t_flexure,basin_mean_t_flexure - 2*basin_std_t_flexure, color='indianred', alpha=0.33, zorder=1)

    # Axis limits
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 200)
    ax2.set_ylim(-2000, 0)

    # Tick labels
    if j in [1, 2, 4, 5]:
        ax.tick_params(axis='y', labelleft=False)
    if j in [0, 1, 3, 4]:
        ax2.tick_params(axis='y', labelright=False)
    if j in [0, 1, 2]:
        ax.tick_params(axis='x', labelbottom=False)
    # Axis labels
    if j in [3, 4, 5]:
        ax.set_xlabel('Distance (km)')
    if j in [0, 3]:
        ax.set_ylabel('Basin elevation (m)',color='darkslategray')
    if j in [2, 5]:
        ticks_y = ticker.FuncFormatter(lambda y, pos: f'{y*1e-3:g}')
        ax2.yaxis.set_major_formatter(ticks_y)
        ax2.set_ylabel('Basin flexure (km)',color='darkred')

    # Panel title
    ax.set_title(f'Time: {time/1e6:g} Myr', size=10)
    time += time_step

fig.subplots_adjust(top=0.925, bottom=0.155,left=0.1, right=0.9,wspace=0.1, hspace=0.3)

# fig.savefig('figure_basin_transversal_elevation+flexure_post-orogenic.png', dpi=720)
# fig.savefig('figure_basin_transversal_elevation+flexure_post-orogenic.pdf', dpi=720)

#%%=========================================================================%%#
# ---------------- STRATIGRAPHIC EVOLUTION OF FORELAND BASIN ---------------- #

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7.125, 5.5), sharex=True, sharey=True)

# Simulation times to display (yr)
times = np.arange(10e6, 60e6+10e6, 10e6)

# Interval between plotted stratigraphic horizons (yr)
horizon_step = 2e6

# Spatial extent of the foreland basin
y_min = int(0.30*(shape_y - 1))
y_max = int(0.70*(shape_y - 1))

# Extract stratigraphic horizons
strati = out_ds.strati__elevation.isel(y=slice(y_min, y_max), x=slice(0, x_position))

# Extract topographic surface
topography = out_ds.topography__elevation.isel(y=slice(y_min, y_max),x=slice(0, x_position))

# Mean cross-sections along the basin
strati_mean = strati.mean(dim='y')
topography_mean = topography.mean(dim='y')

# Distance in km
x = strati_mean.x.values*1e-3

# Colour scale for stratigraphic formation time
cmap = plt.get_cmap('viridis')
norm = mcolors.Normalize(vmin=0, vmax=60)

for j, (ax, time) in enumerate(zip(axes.flat, times)):

    # Select horizons formed up to the observation time
    horizons = np.arange(0, time+horizon_step, horizon_step)

    # Extract stratigraphic section at the observation time
    section = strati_mean.sel(out=time, horizon=horizons)

    # Contemporary topographic surface (km)
    surface = topography_mean.sel(out=time).values * 1e-3

    # Initial stratigraphic horizon (km)
    basement = section.sel(horizon=0).values * 1e-3

    # Fill sedimentary intervals
    for k in range(len(horizons)-1):

        h_lower = horizons[k]
        h_upper = horizons[k+1]

        z_lower = section.sel(horizon=h_lower).values*1e-3

        z_upper = section.sel(horizon=h_upper).values*1e-3

        # Mean formation time of the interval (Myr)
        formation_time = (h_lower+h_upper)/2*1e-6

        # Fill stratigraphic unit
        ax.fill_between(x, z_lower, z_upper, where=(z_upper > z_lower), color=cmap(norm(formation_time)), alpha=0.85, linewidth=0)

    # Plot individual stratigraphic horizons
    for h in horizons:

        z = section.sel(horizon=h).values * 1e-3

        ax.plot(x, z,color='black',linewidth=0.35,alpha=0.65)

    # Initial basement horizon
    ax.plot(x, basement, color='darkred', linewidth=1.5, zorder=10)

    # Contemporary topographic surface
    ax.plot(x, surface, color='black', linewidth=1.5, zorder=11)

    # Sea level
    ax.axhline(y=0, color='steelblue', linestyle='--', linewidth=0.6, alpha=0.7)

    # Axis limits
    ax.set_xlim(x[0], x[-1])

    # Panel title
    ax.set_title(f'Time: {time/1e6:g} Myr', fontsize=10)

    # Axis labels
    if j in [0, 3]:
        ax.set_ylabel('Elevation (km)')

    if j in [3, 4, 5]:
        ax.set_xlabel('Distance (km)')

# Figure layout
fig.subplots_adjust(top=0.95, bottom=0.25, left=0.11, right=0.97, wspace=0.12, hspace=0.2)

# Common colour bar
sm = plt.cm.ScalarMappable(cmap=cmap,norm=norm)
sm.set_array([])

cax = fig.add_axes([0.11, 0.1, 0.85, 0.025])
CB = fig.colorbar(sm, cax=cax, orientation='horizontal', ticks=np.arange(0, 61, 10))
CB.set_label('Stratigraphic formation time (Myr)')

# Save figure
# fig.savefig('figure_foreland_basin_stratigraphic_evolution.png', dpi=720, bbox_inches='tight')
# fig.savefig('figure_foreland_basin_stratigraphic_evolution.pdf', bbox_inches='tight')

#%%=========================================================================%%#
# ------------------ 3D LANDSCAPE VISUALIZATION ----------------------------- #

# Simulation time
time = 40e6

# Vertical exaggeration
VE = 15

# Spatial coordinates (km)
x = out_ds.x.values * 1e-3
y = out_ds.y.values * 1e-3

X, Y = np.meshgrid(x, y, indexing='ij')

# Topographic elevation (km)
Z = out_ds.topography__elevation.sel(
    out=time
).transpose('x', 'y').values * 1e-3

# Create structured grid
grid = pv.StructuredGrid(X, Y, Z*VE)

# Store true elevation for colour mapping
grid.point_data['Elevation (m)'] = (
    Z*1e3
).ravel(order='F')

# Create plotter
plotter = pv.Plotter(
    notebook=False,
    off_screen=False,
    window_size=(1600, 1000)
)

plotter.set_background('white')

# Add topographic surface
plotter.add_mesh(
    grid,
    scalars='Elevation (m)',
    cmap='terrain',
    smooth_shading=True,
    show_edges=False,
    ambient=0.25,
    diffuse=0.75,
    specular=0.1,
    scalar_bar_args={
        'title': 'Elevation (m)',
        'vertical': False,
        'position_x': 0.25,
        'position_y': 0.05,
        'width': 0.5,
        'height': 0.08
    }
)

# Camera orientation
plotter.view_isometric()

plotter.camera.azimuth = 35
plotter.camera.elevation = 25

# Add lighting
plotter.enable_eye_dome_lighting()

# Title
plotter.add_text(
    f'Time: {time/1e6:g} Myr',
    position='upper_left',
    font_size=14,
    color='black'
)

# Display interactive figure
plotter.show()

# Save figure if needed
# plotter.show(screenshot='landscape_3D_40Myr.png')

#%%=========================================================================%%#
# ------------ 3D GEOLOGICAL BLOCK: MOUNTAIN RANGE + FORELAND BASIN --------- #

start_time = perf_counter()

print('Starting 3D geological block construction...',
      flush=True)

# =========================================================================
# 1. VISUALIZATION PARAMETERS
# =========================================================================

# Observation time (yr)
time = 60e6

# Vertical exaggeration
VE = 25

# Sea level (m)
sea_level = 0.0

# Stratigraphic horizon interval (yr)
horizon_step = 2e6

# Major stratigraphic horizon interval (yr)
major_horizon_step = 10e6

# Additional basement thickness (km)
basement_thickness = 0.5

# Display options
show_water = True
show_stratigraphy = True
show_horizon_lines = True
show_basement = True
show_elevation_colorbar = True
show_stratigraphy_colorbar = True

# Elevation colour scale (m)
zmin = -100
zmax = 2000

# Water transparency
water_opacity = 0.45

# Window dimensions
window_size = (1800, 1100)


# =========================================================================
# 2. EXTRACT MODEL TOPOGRAPHY
# =========================================================================

# Spatial coordinates (km)
x = out_ds.x.values * 1e-3
y = out_ds.y.values * 1e-3

X, Y = np.meshgrid(x, y, indexing='ij')

# Topographic elevation (km)
Z = out_ds.topography__elevation.sel(
    out=time
).transpose(
    'x', 'y'
).values * 1e-3

# Create topographic mesh
grid = pv.StructuredGrid(
    X,
    Y,
    Z * VE
)

# Store actual elevation (m), without vertical exaggeration
grid.point_data['Elevation (m)'] = (
    Z * 1e3
).ravel(order='F')


# =========================================================================
# 3. TOPOGRAPHIC COLOUR MAP
# =========================================================================

terrain_colors = [
    (-100, '#294B78'),
    (-70,  '#365E8A'),
    (-50,  '#527FA8'),
    (-25,  '#709DBD'),
    (-10,  '#8FB8CF'),
    (0,    '#C2D5D8'),
    (1,    '#B5C99A'),
    (25,   '#A5BC83'),
    (50,   '#96AD70'),
    (100,  '#87A15F'),
    (200,  '#789653'),
    (400,  '#5F8045'),
    (600,  '#71864E'),
    (800,  '#8D925C'),
    (1000, '#A49B68'),
    (1250, '#B09A78'),
    (1500, '#A08765'),
    (1750, '#89694C'),
    (2000, '#654936')
]

terrain_cmap = mcolors.LinearSegmentedColormap.from_list(
    'geological_terrain',
    [
        ((z-zmin)/(zmax-zmin), color)
        for z, color in terrain_colors
    ],
    N=4096
)


# =========================================================================
# 4. STRATIGRAPHIC COLOUR MAP
# =========================================================================

strati_cmap = mcolors.LinearSegmentedColormap.from_list(
    'geological_time',
    [
        (0/60,  '#253B80'),
        (10/60, '#4575B4'),
        (20/60, '#66C2A5'),
        (30/60, '#A6D96A'),
        (40/60, '#FEE08B'),
        (50/60, '#F46D43'),
        (60/60, '#A50026')
    ],
    N=256
)

strati_norm = mcolors.Normalize(
    vmin=0,
    vmax=60
)


# =========================================================================
# 5. EXTRACT STRATIGRAPHIC HORIZONS
# =========================================================================

print('Extracting stratigraphic horizons...',
      flush=True)

strati = out_ds.strati__elevation.sel(out=time)

# Available stratigraphic horizons
available_horizons = strati.horizon.values

# Select horizons already formed at the observation time
horizons = available_horizons[
    (available_horizons >= 0) &
    (available_horizons <= time)
]

# Select desired temporal resolution
horizons = horizons[
    np.isclose(
        horizons / horizon_step,
        np.round(horizons / horizon_step),
        rtol=0,
        atol=1e-8
    )
]

horizons = np.sort(horizons)

if len(horizons) == 0:
    raise ValueError('No stratigraphic horizons available.')

# Extract stratigraphic elevations (km)
H = strati.sel(
    horizon=horizons
).transpose(
    'horizon', 'x', 'y'
).values * 1e-3

# Initial stratigraphic horizon
basement = H[0].copy()

# Fixed block bottom for all simulation times
# Based on the deepest initial horizon throughout the simulation

global_basement_min = float(
    out_ds.strati__elevation.sel(
        horizon=0
    ).min(skipna=True)
) * 1e-3

global_topography_min = float(
    out_ds.topography__elevation.min(skipna=True)
) * 1e-3

block_bottom = min(
    global_basement_min,
    global_topography_min
) - basement_thickness


# =========================================================================
# 6. CREATE GEOLOGICAL FACE FUNCTION
# =========================================================================

def create_geological_face(
        x_line,
        y_line,
        z_lower,
        z_upper,
        VE):

    """
    Create a vertical geological surface between
    two successive stratigraphic horizons.

    All spatial coordinates are expressed in km.
    """

    x_line = np.asarray(x_line)
    y_line = np.asarray(y_line)

    z_lower = np.asarray(z_lower)
    z_upper = np.asarray(z_upper)

    points = []
    faces = []

    for k in range(len(x_line)-1):

        coordinates = [
            x_line[k],
            x_line[k+1],
            y_line[k],
            y_line[k+1],
            z_lower[k],
            z_lower[k+1],
            z_upper[k],
            z_upper[k+1]
        ]

        if not np.all(np.isfinite(coordinates)):
            continue

        # Sedimentary thickness at both ends
        t1 = z_upper[k] - z_lower[k]
        t2 = z_upper[k+1] - z_lower[k+1]

        # No preserved sediment
        if t1 <= 0 and t2 <= 0:
            continue

        # Lower vertices
        p0 = np.array([
            x_line[k],
            y_line[k],
            z_lower[k] * VE
        ])

        p1 = np.array([
            x_line[k+1],
            y_line[k+1],
            z_lower[k+1] * VE
        ])

        # Upper vertices
        p2 = np.array([
            x_line[k+1],
            y_line[k+1],
            z_upper[k+1] * VE
        ])

        p3 = np.array([
            x_line[k],
            y_line[k],
            z_upper[k] * VE
        ])

        # Handle pinch-outs and crossing horizons
        # by interpolating the zero-thickness position

        if t1 < 0 and t2 > 0:

            fraction = -t1 / (t2-t1)

            pinch = p0 + fraction * (p1-p0)

            vertices = [pinch, p1, p2]

        elif t1 > 0 and t2 < 0:

            fraction = t1 / (t1-t2)

            pinch = p0 + fraction * (p1-p0)

            vertices = [p0, pinch, p3]

        elif np.isclose(t1, 0, rtol=0, atol=1e-12):

            vertices = [p0, p1, p2]

        elif np.isclose(t2, 0, rtol=0, atol=1e-12):

            vertices = [p0, p1, p3]

        else:

            vertices = [p0, p1, p2, p3]

        start = len(points)

        points.extend(vertices)

        faces.extend([
            len(vertices),
            *range(start, start+len(vertices))
        ])

    if len(faces) == 0:
        return None

    return pv.PolyData(
        np.asarray(points),
        np.asarray(faces, dtype=np.int64)
    )


# =========================================================================
# 7. DEFINE THE FOUR GEOLOGICAL WALLS
# =========================================================================

# The model arrays are organized as (x, y).

boundaries = [
    (0, slice(None)),     # x minimum
    (-1, slice(None)),    # x maximum
    (slice(None), 0),     # y minimum
    (slice(None), -1)     # y maximum
]


# =========================================================================
# 8. INITIALIZE PYVISTA PLOTTER
# =========================================================================

plotter = pv.Plotter(
    notebook=False,
    off_screen=False,
    window_size=window_size
)

plotter.set_background('white')

# Improve rendering of transparent surfaces
plotter.enable_depth_peeling()


# =========================================================================
# 9. ADD TOPOGRAPHIC SURFACE
# =========================================================================

terrain_actor = plotter.add_mesh(
    grid,
    scalars='Elevation (m)',
    cmap=terrain_cmap,
    clim=[zmin, zmax],
    n_colors=4096,
    smooth_shading=True,
    show_edges=False,
    lighting=True,
    ambient=0.20,
    diffuse=0.80,
    specular=0.05,
    show_scalar_bar=False
)


# =========================================================================
# 10. ADD MARINE ENVIRONMENT
# =========================================================================

water_depth = sea_level - Z*1e3

if show_water and np.any(water_depth > 0):

    # Horizontal sea surface
    Z_water = np.full_like(
        Z,
        sea_level * 1e-3 * VE
    )

    water_grid = pv.StructuredGrid(
        X,
        Y,
        Z_water
    )

    water_grid.point_data['Water depth (m)'] = (
        water_depth.ravel(order='F')
    )

    # Retain submerged portions only
    water_surface = water_grid.clip_scalar(
        scalars='Water depth (m)',
        value=0.0,
        invert=False
    )

    if water_surface.n_cells > 0:

        plotter.add_mesh(
            water_surface,
            color='#528BC4',
            opacity=water_opacity,
            smooth_shading=True,
            show_edges=False,
            show_scalar_bar=False,
            ambient=0.50,
            diffuse=0.50,
            specular=0.35,
            specular_power=30
        )


# =========================================================================
# 11. PREPARE PRESERVED STRATIGRAPHIC GEOMETRY
# =========================================================================

# Prevent horizons from being displayed above the current
# topographic surface.
#
# This modifies only the visualization arrays, not out_ds.

H_plot = np.minimum(H, Z[np.newaxis, :, :])

basement_plot = H_plot[0]

# Report inconsistencies in the original data
# before constructing the geological faces.

above_surface = np.sum(
    H > Z[np.newaxis, :, :] + 1e-8
)

negative_intervals = np.sum(
    np.diff(H, axis=0) < -1e-8
)

if above_surface > 0:
    print('Warning: horizons above surface:', above_surface)

if negative_intervals > 0:
    print('Warning: crossing intervals:', negative_intervals)


# =========================================================================
# 12. ADD BASEMENT BLOCK
# =========================================================================

print('Constructing basement block...',
      flush=True)

if show_basement:

    for idx in boundaries:

        x_line = X[idx]
        y_line = Y[idx]

        z_upper = basement_plot[idx]

        z_lower = np.full_like(
            z_upper,
            block_bottom
        )

        basement_face = create_geological_face(
            x_line,
            y_line,
            z_lower,
            z_upper,
            VE
        )

        if basement_face is not None:

            plotter.add_mesh(
                basement_face,
                color='#625B54',
                show_edges=False,
                lighting=True,
                ambient=0.55,
                diffuse=0.45,
                specular=0.0
            )


# =========================================================================
# 13. ADD SEDIMENTARY STRATIGRAPHIC LAYERS
# =========================================================================

if show_stratigraphy:

    for k in tqdm(
        range(len(horizons)-1),
        desc='Building sedimentary layers',
        unit='layer',
        ncols=90):

        # Successive stratigraphic horizons
        z_lower = H_plot[k]
        z_upper = H_plot[k+1]

        # Mean formation time of the sedimentary interval
        formation_time = (
            horizons[k] + horizons[k+1]
        ) / 2 * 1e-6

        layer_color = strati_cmap(
            strati_norm(formation_time)
        )[:3]

        # Add sedimentary interval along all four walls
        for idx in boundaries:

            layer_face = create_geological_face(
                X[idx],
                Y[idx],
                z_lower[idx],
                z_upper[idx],
                VE
            )

            if layer_face is not None:

                plotter.add_mesh(
                    layer_face,
                    color=layer_color,
                    show_edges=False,
                    lighting=True,
                    ambient=0.65,
                    diffuse=0.35,
                    specular=0.0
                )


# =========================================================================
# 14. ADD YOUNGEST SEDIMENTARY INTERVAL
# =========================================================================

# Fill the interval between the youngest frozen horizon
# and the current topographic surface.

if show_stratigraphy:

    youngest_color = strati_cmap(
        strati_norm(
            (horizons[-1] + time) / 2 * 1e-6
        )
    )[:3]

    for idx in boundaries:

        youngest_face = create_geological_face(
            X[idx],
            Y[idx],
            H_plot[-1][idx],
            Z[idx],
            VE
        )

        if youngest_face is not None:

            plotter.add_mesh(
                youngest_face,
                color=youngest_color,
                show_edges=False,
                lighting=True,
                ambient=0.65,
                diffuse=0.35,
                specular=0.0
            )


# =========================================================================
# 15. ADD STRATIGRAPHIC HORIZON LINES (OPTIMIZED)
# =========================================================================

if show_stratigraphy and show_horizon_lines:

    for k, h in enumerate(tqdm(
            horizons,
            desc='Building stratigraphic lines',
            unit='horizon',
            ncols=90)):

        # Major stratigraphic boundaries
        if np.isclose(
                h / major_horizon_step,
                np.round(h / major_horizon_step),
                rtol=0,
                atol=1e-8):

            line_color = '#302820'
            line_width = 1.3

        else:

            line_color = '#504840'
            line_width = 0.6

        for idx in boundaries:

            z_line = H_plot[k][idx]

            points = np.column_stack([
                X[idx],
                Y[idx],
                z_line * VE
            ])

            # Identify preserved horizon nodes
            valid = (
                np.all(np.isfinite(points), axis=1) &
                (z_line < Z[idx] - 1e-8)
            )

            # Identify valid line segments
            segment_ids = np.where(
                valid[:-1] & valid[1:]
            )[0]

            if segment_ids.size == 0:
                continue

            # Construct all segments simultaneously
            lines = np.column_stack([
                np.full(segment_ids.size, 2),
                segment_ids,
                segment_ids + 1
            ]).astype(np.int64).ravel()

            # Replace unused invalid coordinates
            # to avoid passing NaN points to VTK
            points[~np.isfinite(points)] = 0.0

            # Create a single mesh for this horizon and wall
            horizon_mesh = pv.PolyData(points)
            horizon_mesh.lines = lines

            plotter.add_mesh(
                horizon_mesh,
                color=line_color,
                line_width=line_width,
                lighting=False
            )


# =========================================================================
# 16. HIGHLIGHT INITIAL BASEMENT HORIZON (OPTIMIZED)
# =========================================================================

if show_basement:

    for idx in tqdm(
            boundaries,
            desc='Building basement boundaries',
            unit='wall',
            ncols=90):

        points = np.column_stack([
            X[idx],
            Y[idx],
            basement_plot[idx] * VE
        ])

        valid = np.all(
            np.isfinite(points),
            axis=1
        )

        segment_ids = np.where(
            valid[:-1] & valid[1:]
        )[0]

        if segment_ids.size == 0:
            continue

        lines = np.column_stack([
            np.full(segment_ids.size, 2),
            segment_ids,
            segment_ids + 1
        ]).astype(np.int64).ravel()

        points[~np.isfinite(points)] = 0.0

        basement_line = pv.PolyData(points)
        basement_line.lines = lines

        plotter.add_mesh(
            basement_line,
            color='#30251E',
            line_width=2.0,
            lighting=False
        )


# =========================================================================
# 17. ADD BOTTOM SURFACE
# =========================================================================

if show_basement:

    bottom_points = np.array([
        [x.min(), y.min(), block_bottom*VE],
        [x.max(), y.min(), block_bottom*VE],
        [x.max(), y.max(), block_bottom*VE],
        [x.min(), y.max(), block_bottom*VE]
    ])

    bottom_faces = np.array([
        4, 0, 1, 2, 3
    ])

    bottom_mesh = pv.PolyData(
        bottom_points,
        bottom_faces
    )

    plotter.add_mesh(
        bottom_mesh,
        color='#625B54',
        show_edges=False,
        ambient=0.55,
        diffuse=0.45
    )


# =========================================================================
# 18. LIGHTING
# =========================================================================

plotter.remove_all_lights()

# Main directional light
light1 = pv.Light(
    position=(100, -500, 400),
    focal_point=(200, 200, 0),
    color='white',
    intensity=1.0,
    light_type='scene light'
)

plotter.add_light(light1)

# Secondary fill light
light2 = pv.Light(
    position=(500, 500, 300),
    focal_point=(200, 200, 0),
    color='white',
    intensity=0.25,
    light_type='scene light'
)

plotter.add_light(light2)


# =========================================================================
# 19. CAMERA AND PROJECTION
# =========================================================================

# Mountain range on the left,
# foreland basin extending towards the right.

plotter.camera_position = [
    (-500, 850, 450),
    (200, 200, -10),
    (0, 0, 1)
]

# Orthographic projection
plotter.enable_parallel_projection()

# Control figure size
plotter.camera.parallel_scale = 270

# Anti-aliasing
plotter.enable_anti_aliasing('ssaa')

plotter.reset_camera_clipping_range()


# =========================================================================
# 20. ELEVATION COLOUR BAR
# =========================================================================

if show_elevation_colorbar:

    plotter.add_scalar_bar(
        title='Elevation (m)',
        mapper=terrain_actor.mapper,
        vertical=False,
        position_x=0.07,
        position_y=0.04,
        width=0.38,
        height=0.08,
        color='black',
        title_font_size=14,
        label_font_size=11,
        n_labels=5,
        fmt='%.0f'
    )


# =========================================================================
# 21. STRATIGRAPHIC COLOUR BAR
# =========================================================================

if show_stratigraphy and show_stratigraphy_colorbar:

    strati_lut = pv.LookupTable(
        cmap=strati_cmap,
        n_values=256,
        scalar_range=(0, 60)
    )

    strati_mapper = pv.DataSetMapper()

    strati_mapper.lookup_table = strati_lut

    strati_mapper.scalar_range = (0, 60)

    plotter.add_scalar_bar(
        title='Stratigraphic formation time (Myr)',
        mapper=strati_mapper,
        vertical=False,
        position_x=0.55,
        position_y=0.04,
        width=0.38,
        height=0.08,
        color='black',
        title_font_size=14,
        label_font_size=11,
        n_labels=7,
        fmt='%.0f'
    )


# =========================================================================
# 22. FIGURE ANNOTATIONS
# =========================================================================

plotter.add_text(
    f'Time: {time/1e6:g} Myr',
    position='upper_left',
    font_size=18,
    color='black'
)

plotter.add_text(
    f'Vertical exaggeration: {VE}x',
    position='upper_right',
    font_size=12,
    color='black'
)


# =========================================================================
# 23. GEOLOGICAL DIAGNOSTICS
# =========================================================================

# Foreland basin sediment thickness (m)
sediment_thickness = (
    Z[:x_position, :] -
    basement[:x_position, :]
) * 1e3

# Foreland basin water depth
basin_water_depth = water_depth[:x_position, :]

submerged_percentage = (
    np.mean(basin_water_depth > 0) * 100
)

print('\n' + '='*65)
print('GEOLOGICAL BLOCK DIAGNOSTICS')
print('='*65)

print(f'Observation time: {time/1e6:g} Myr')

print(f'Vertical exaggeration: {VE}x')

print(f'Number of stratigraphic horizons: {len(horizons)}')

print(f'Minimum topographic elevation: '
      f'{np.nanmin(Z)*1e3:.2f} m')

print(f'Maximum topographic elevation: '
      f'{np.nanmax(Z)*1e3:.2f} m')

print(f'Minimum basement elevation: '
      f'{np.nanmin(basement)*1e3:.2f} m')

print(f'Maximum basement elevation: '
      f'{np.nanmax(basement)*1e3:.2f} m')

print(f'Block bottom: {block_bottom*1e3:.2f} m')

print(f'Minimum basin sediment thickness: '
      f'{np.nanmin(sediment_thickness):.2f} m')

print(f'Maximum basin sediment thickness: '
      f'{np.nanmax(sediment_thickness):.2f} m')

print(f'Mean basin sediment thickness: '
      f'{np.nanmean(sediment_thickness):.2f} m')

print(f'Submerged basin percentage: '
      f'{submerged_percentage:.2f}%')

print(f'Negative stratigraphic intervals: '
      f'{negative_intervals}')

print(f'Horizon nodes above topography: '
      f'{above_surface}')

print('='*65 + '\n')


# =========================================================================
# 24. DISPLAY INTERACTIVE FIGURE
# =========================================================================

elapsed = perf_counter() - start_time

print(f'Mesh construction completed in {elapsed:.2f} seconds.')

print(f'Number of rendering actors: {len(plotter.actors)}')

print('Opening interactive 3D window...', flush=True)

plotter.show()


# =========================================================================
# 25. OPTIONAL: SAVE HIGH-RESOLUTION FIGURE
# =========================================================================

# Replace plotter.show() above with:
#
# plotter.show(
#     screenshot=f'geological_block_{time/1e6:g}Myr.png'
# )

#%%=========================================================================%%#
# --------------------- SEDIMENT FLUX OUT OF THE SYSTEM --------------------- #

fig = plt.figure(figsize=(7,3))
ax1 = fig.add_subplot(111)

flux = np.sum(out_ds.sel().erosion__height[:,:,:], axis=(1,2))
smooth_flux = savgol_filter(flux, 31, 3)

speed = np.gradient(smooth_flux)
smooth_speed = savgol_filter(speed, 31, 3)

acceleration = np.gradient(smooth_speed)
smooth_acceleration = savgol_filter(acceleration, 31, 3)

ax1.plot(np.arange(0,301), flux, 'o', color='powderblue', ms=3.5, mec='k', mew=0.75)
ax1.plot(smooth_flux, color='darkslategray', ls='-', lw=2)
ax1.axhline(y=0, ls='-.', color='darkslategray', lw=1.5)

ax2 = ax1.twinx()
ax2.plot(np.arange(0,301), acceleration, 'o', color='lightcoral', ms=3.5, mec='k', mew=0.75)
ax2.plot(smooth_acceleration, color='darkred', ls='-', lw=2)
ax2.axhline(y=0, ls='-.', color='darkred', lw=1.5)

ax1.axvline(x=200, ls='--', color='k', lw=1.5)
ax1.text(x=0.33, y=1.05, s='Syn-Orogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)
ax1.text(x=0.84, y=1.05, s='Post-Orogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)

ax1.set_xlabel('Time (Myrs)')
ax1.set_ylabel('Sediment flux (km$^{3}$.Myrs$^{-1}$ x10$^{8}$)', color='darkslategray')
ax2.set_ylabel('Sediment flux acceleration\n(km$^{3}$.Myrs$^{-3}$ x10$^{6}$)', color='darkred')
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x*2e5*1e-6))
ax1.xaxis.set_major_formatter(ticks_x)
ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:.2f}'.format(y*(length_x/shape_x)*(length_y/shape_y)*5*1e-3*1e-8))
ax1.yaxis.set_major_formatter(ticks_y)
ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:.2f}'.format(y*(length_x/shape_x)*(length_y/shape_y)*5*1e-3*1e-6))
ax2.yaxis.set_major_formatter(ticks_y)

ax1.axis([0,300,ax1.axis()[2],ax1.axis()[3]])
fig.tight_layout()

# fig.savefig('figure_sediment_outflux_of_model.png', dpi=720)
# fig.savefig('figure_sediment_outflux_of_model.pdf', dpi=720)

#%%=========================================================================%%#
# ---------------------- SENSIVITY MODEL ANALYSES --------------------------- #

n_run = 20
basin_erodibility = [5.0e-7, 6.0e-7, 7.0e-7, 8.0e-7, 9.0e-7, 1.0e-6, 2.0e-6, 3.0e-6, 4.0e-6, 5.0e-6, 6.0e-6, 7.0e-6, 8.0e-6, 9.0e-6, 1.0e-5, 2.0e-5, 3.0e-5, 4.0e-5, 5.0e-5, 6.0e-5]
range_erodibility = [1.0e-7, 2.0e-7, 3.0e-7, 4.0e-7, 5.0e-7, 6.0e-7, 7.0e-7, 8.0e-7, 9.0e-7, 1.0e-6, 2.0e-6, 3.0e-6, 4.0e-6, 5.0e-6, 6.0e-6, 7.0e-6, 8.0e-6, 9.0e-6, 1.0e-5, 2.0e-5]
flexure = [13e3, 14e3, 15e3, 16e3, 17e3, 18e3, 19e3, 20e3, 21e3, 22e3, 23e3, 24e3, 25e3, 26e3, 27e3, 28e3, 29e3, 30e3, 31e3, 32e3]
uplift_rate = [1.1e-4, 1.3e-4, 1.5e-4, 1.7e-4, 1.9e-4, 2.1e-4, 2.3e-4, 2.5e-4, 2.7e-4, 2.9e-4, 3.1e-4, 3.3e-4, 3.5e-4, 3.7e-4, 3.9e-4, 4.1e-4, 4.3e-4, 4.5e-4, 4.7e-4, 4.9e-4]

flux = [np.array(()) for i in range(n_run)]

start_time = datetime.datetime.now()
for s in range(0, n_run):
    
    U = np.zeros((1201))
    U[0:800] = uplift_rate[s]
    U_update = uplift_rate[s]
    for u in range(800, 825):
        U[u] = U_update - (uplift_rate[s]-0)/(825-800)
        U_update = U[u]
    in_vars = {'var_uplift__uplift_rate_right': ('time', U),}
    
    #in_vars = {'spl__k_coef_soil': basin_erodibility[s]}
    
    #in_vars = {'spl__k_coef_bedrock': range_erodibility[s]}
    
    #in_vars = {'flexure__e_thickness': flexure[s]}
    
    with landscape_model:
        in_ds = in_ds.xsimlab.update_vars(input_vars=in_vars)
    print('run landscape model with parameter: ' + str(uplift_rate[s]))
    out_ds = in_ds.xsimlab.run(model=landscape_model)
    out_ds = out_ds.set_index(x='grid__x', y='grid__y', horizon='strati__freeze_time')
    
    flux[s] = np.sum(out_ds.sel().erosion__height[:,:,:], axis=(1,2))
    
end_time = datetime.datetime.now()
print('Model duration time: {}'.format(end_time-start_time))   

#%%=========================================================================%%#
# ------- SENSITIVITY ANALYSES ON SEDIMENT FLUX OUT OF THE SYSTEM ----------- #

fig = plt.figure(figsize=(7,3))
ax1 = fig.add_subplot(111)

smooth_flux = [np.array(()) for i in range(n_run)]
for s in range(n_run):
    smooth_flux[s] = savgol_filter(flux[s], 31, 3)

color = ['darkred', 'darkgoldenrod', 'darkolivegreen', 'steelblue', 'darkorchid']
for s in range(5):
    cc = make_rgb_transparent(colors.to_rgb(color[s]), (1,1,1), 0.25)
    ax1.plot(np.arange(0,301), flux[s], 'o', color=cc, ms=4, mec='k', mew=0.75, zorder=2)
    ax1.plot(smooth_flux[s], color=color[s], ls='-', lw=2, zorder=3)

ax1.axvline(x=200, ls='--', color='k', lw=1.5, zorder=1)
ax1.text(x=0.33, y=1.05, s='Syn-Orogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)
ax1.text(x=0.84, y=1.05, s='Post-Orogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)

text = range_erodibility
legend = [lines.Line2D([0], [0], color=color[0], label=str(text[0]*1e-3)),
          lines.Line2D([0], [0], color=color[1], label=str(text[1]*1e-3)),
          lines.Line2D([0], [0], color=color[2], label=str(text[2]*1e-3)),
          lines.Line2D([0], [0], color=color[3], label=str(text[3]*1e-3)),
          lines.Line2D([0], [0], color=color[4], label=str(text[4]*1e-3))]

ax1.legend(title='Flexure (km):', handles=legend, ncol=1, labelspacing=0.25, loc='best', fancybox=False, framealpha=1, edgecolor='k')

ax1.axis([0, 300, ax1.axis()[2], ax1.axis()[3]])
ax1.set_xlabel('Time (Myrs)')
ax1.set_ylabel('Sediment flux x10$^{8}$ (km$^{3}$.Myrs$^{-1}$ )')
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x*2e5*1e-6))
ax1.xaxis.set_major_formatter(ticks_x)
ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:.2f}'.format(y*(length_x/shape_x)*(length_y/shape_y)*5*1e-3*1e-8))
ax1.yaxis.set_major_formatter(ticks_y)

fig.tight_layout()
# fig.savefig('figure_sed-out_sensivity-analyses_flexure.png', dpi=720)
# fig.savefig('figure_sed-out_sensivity-analyses_flexure.pdf', dpi=720)

#%%=========================================================================%%#
# -------- SENSITIVITY ANALYSES ON POST INCREASE SEDIMENT OUTFLUX ----------- #

smooth_flux = [np.array(()) for i in range(n_run)]
post = np.zeros((n_run))
incer = np.zeros((n_run))
for i in range(n_run):
    smooth_flux[i] = savgol_filter(flux[i], 31, 3)
    post[i] = np.max(smooth_flux[i][200:300]) - smooth_flux[i][200]
    incer[i] = abs(np.max(smooth_flux[i][200:300]) - np.max(flux[i][200:300])) + abs(smooth_flux[i][200] - flux[i][200])

# figure plotting
fig = plt.figure(figsize=(3.5,3.5))
ax1 = fig.add_subplot(111)
ax1.errorbar(np.arange(n_run), post, yerr=incer, capsize=5.0, mew=1.25, fmt='--o', color='steelblue', mec='black', ecolor='black')

# set the x axis
ax1.set_xticks(np.arange(0,20,1))
new_tick_label = ['{0:0.1e}'.format(x) for x in uplift_rate]
ax1.set_xticklabels(new_tick_label, rotation=66)
plt.setp(ax1.get_xticklabels()[1::2], visible=False)

# set the y axis
ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:.2f}'.format(y*(length_x/shape_x)*(length_y/shape_y)*5*1e-3*1e-8))
ax1.yaxis.set_major_formatter(ticks_y)

# set label
# ax1.set_xlabel('Basin Erodibility')
# ax1.set_xlabel('Range Erodibility')
# ax1.set_xlabel('Elastic thickness (m))
ax1.set_xlabel('Uplift Rate (m.yr$^{-1}$)')
ax1.set_ylabel('Sediment Flux Increase\nx10$^{8}$ (km$^{3}$.Myrs$^{-1}$)')

fig.tight_layout()
fig.savefig('figure_post-increase_uplift_large.png', dpi=720)
fig.savefig('figure_post-increase_uplift_large.pdf', dpi=720)
