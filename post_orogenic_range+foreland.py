"""
Created on Thu Feb 25 10:34:45 2021
@author: thomas
"""

import xsimlab
import xarray
import fastscape
#import fastscape_custom_functions
import matplotlib
import matplotlib.font_manager
import datetime
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as lines
from matplotlib import colors
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.signal import savgol_filter

# print fastcape, xarray and xsimlab version
print('xarray version: ', xarray.__version__)
print('xsimlab version: ', xsimlab.__version__)
print('fastscape version: ', fastscape.__version__)

# set family and size font to arial and 10
font = {'family':'arial', 'size':11}
matplotlib.rc('font', **font)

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
                                 Escarpment,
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
in_ds = xsimlab.create_setup(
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
                #'strati__elevation',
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

sys.exit('...')

#%%=========================================================================%%#
# ------------------------------ RUN SINGLE MODEL ----------------------------#

start_time = datetime.datetime.now()

out_ds = in_ds.xsimlab.run(model=landscape_model)
out_ds = out_ds.set_index(x='grid__x', y='grid__y', horizon='strati__freeze_time')

end_time = datetime.datetime.now()
print('Model duration time: {}'.format(end_time-start_time))

sys.exit('...')

#%%=========================================================================%%#
# ----------------------- RANGE AND BASIN ELEVATION --------------------------#

fig = plt.figure(figsize=(3.1, 3.5))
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
ax1.text(x=0.33, y=1.15, s='Syn-\nOrogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)
ax1.text(x=0.84, y=1.15, s='Post-\nOrogenic', horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)

ax1.axis([0, 300, 0, ax1.axis()[3]])
ax1.set_xticklabels([])
ax1.set_ylabel('Range elevation (m)')

ax2.axis([0, 300, ax2.axis()[2], ax2.axis()[3]])
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x*2e5/1e6))
ax2.xaxis.set_major_formatter(ticks_x)
ax2.set_xlabel('Time (Myrs)')
ax2.set_ylabel('Basin elevation (m)')

fig.subplots_adjust(top=0.9, bottom=0.125, left=0.225, right=0.95, wspace=0.2)

# fig.savefig('figure_range+basin_mean_elevation.png', dpi=720)
# fig.savefig('figure_range+basin_mean_elevation.pdf', dpi=720)

#%%=========================================================================%%#
# -------------- EROSION AND DEPOSITION PATTERN OF FORELAND BASIN ----------- #

fig = plt.figure(figsize=(7.0,8.0))
spec = fig.add_gridspec(6, 3, width_ratios = [1,1,1], height_ratios = [0.0,1,4,0.0,1,4], wspace=0.25)

time = 40e6
time_step = 0.8e6
mean_erosion_rate = np.zeros(150)
vmin = -0.00005
vmax = 0.00005
norm = mcolors.DivergingNorm(vmin=vmin, vmax=vmax, vcenter=0)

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
            E1 = ax.imshow(erosion_rate, vmin=vmin, vmax=vmax, cmap='RdBu_r', norm=norm)
            ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(round(x/(200)*4e5*1e-3),1))
            ax.xaxis.set_major_formatter(ticks_x)
            ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(round(y/(200)*4e5*1e-3),1))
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

fig.savefig('figure_basin_erosion+deposition_high-time-resolution.png', dpi=720)
fig.savefig('figure_basin_erosion+deposition_high-time-resolution.pdf', dpi=720)

#%%=========================================================================%%#
# ----------- TRANSVERSALE ELEVATION AND FLEXURE OF FORELAND BASIN ---------- #

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7,3.33))

time = 40e6
time_step = 4e6
j=0
for ax in axes.flat:
    
    basin_mean_t_elevation = np.mean(out_ds.sel(out=time).topography__elevation[60:140,0:149], axis=0)
    basin_std_t_elevation = np.std(out_ds.sel(out=time).topography__elevation[60:140,0:149], axis=0)
    basin_mean_t_flexure = np.mean(out_ds.sel(out=time, horizon=0e6).strati__elevation[60:140,0:149], axis=0)
    basin_std_t_flexure = np.std(out_ds.sel(out=time, horizon=0e6).strati__elevation[60:140,0:149], axis=0)

    ax.plot(basin_mean_t_elevation, color='darkslategray', zorder=8)
    ax.plot(basin_mean_t_elevation+2*basin_std_t_elevation, color='steelblue', zorder=7)
    ax.plot(basin_mean_t_elevation-2*basin_std_t_elevation, color='steelblue', zorder=6)
    ax.fill_between(np.arange(0,149), basin_mean_t_elevation+2*basin_std_t_elevation, basin_mean_t_elevation-2*basin_std_t_elevation, color='steelblue', alpha=0.33, zorder=5)
    
    ax2 = ax.twinx()
    ax2.plot(basin_mean_t_flexure, color='darkred', zorder=4)
    ax2.plot(basin_mean_t_flexure+2*basin_std_t_flexure, color='indianred', zorder=3)
    ax2.plot(basin_mean_t_flexure-2*basin_std_t_flexure, color='indianred', zorder=2)
    ax2.fill_between(np.arange(0,149), basin_mean_t_flexure+2*basin_std_t_flexure, basin_mean_t_flexure-2*basin_std_t_flexure, color='indianred', alpha=0.33, zorder=1)
        
    ax.axis([0,148,0,200])
    ax2.axis([0,148,-2000,0])
    
    if j in [1,2,4,5]:
        ax.set_yticklabels([])
    if j in [0,1,3,4]:
        ax2.set_yticklabels([])
    if j in [0,1,2]:
        ax.set_xticklabels([])
    if j in [3,4,5]:
        ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x/(200)*4e5*1e-3))
        ax.xaxis.set_major_formatter(ticks_x)
        ax.set_xlabel('Distance (km)')
    if j in [0,3]:
        ax.set_ylabel('Basin elevation (m)', color='darkslategray')
    if j in [2,5]:
        ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(y*1e-3))
        ax2.yaxis.set_major_formatter(ticks_y)
        ax2.set_ylabel('Basin flexure (km)', color='darkred')
                
    ax.set_title('Time: ' + str(time/1e6) + ' Myrs', size=10)
    time = time + time_step
    j = j + 1

fig.subplots_adjust(top=0.925, bottom=0.155, left=0.1, right=0.9, wspace=0.1, hspace=0.3) 

# fig.savefig('figure_basin_transversal_elevation+flexure_post-orogenic.png', dpi=720)
# fig.savefig('figure_basin_transversal_elevation+flexure_post-orogenic.pdf', dpi=720)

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
