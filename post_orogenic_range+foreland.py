"""
Created on Thu Feb 25 10:34:45 2021
@author: thomas
"""

import xsimlab
import xarray
import fastscape
import fastscape_custom_functions
import matplotlib
import matplotlib.font_manager
import datetime
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable

# print fastcape, xarray and xsimlab version
print('xarray version: ', xarray.__version__)
print('xsimlab version: ', xsimlab.__version__)
print('fastscape version: ', fastscape.__version__)

# set family and size font to arial and 10
font = {'family':'arial', 'size':10}
matplotlib.rc('font', **font)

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
# define uplift 
U = np.zeros((1201))
U[0:800] = 3e-4
U_update = 3e-4
for u in range(800, 825):
    U[u] = U_update - (3e-4-0)/(825-800)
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
        'grid__shape': ('shape_yx', [201, 201]),
        'grid__length': ('shape_yx', [4e5, 4e5]),
        'boundary__status': ('border', ['fixed_value', 'core', 'looped', 'looped']),
        'var_uplift':{
                'x_position': 150,
                'uplift_rate_left': 0.0,
                'uplift_rate_right': ('time', U),
                'gradient_left': 1.0,
                'gradient_right': 0.7
        },
        'flow__slope_exp': 1.,
        'spl': {
            'k_coef_bedrock': 1e-6,
            'k_coef_soil': 5e-6,
            'g_coef_bedrock': 1.,
            'g_coef_soil': 1.,
            'area_exp': 0.44,
            'slope_exp': 1.0
        },
        'diffusion': {
            'diffusivity_bedrock': 0.01,
            'diffusivity_soil': 0.01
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
                # 'strati__elevation',
                # 'active_layer__thickness',
                # 'marine__erosion',
                # 'spl__erosion',
                # 'erosion__height',
                # 'erosion__cumulative_height',
                'erosion__rate'],
        None: ['boundary__border',
               'grid__x',
               'grid__y'],
    }
)

#%%=========================================================================%%#

start_time = datetime.datetime.now()

out_ds = in_ds.xsimlab.run(model=landscape_model)
out_ds = out_ds.set_index(x='grid__x', y='grid__y', horizon='strati__freeze_time')

end_time = datetime.datetime.now()
print('Model duration time: {}'.format(end_time-start_time))

sys.exit('...')

#%%=========================================================================%%#

fig = plt.figure(figsize=(3.1, 3.1))
ax1 = fig.add_subplot(211)
ax2 = fig.add_subplot(212)

range_mean_elevation = np.mean(out_ds.sel().topography__elevation[:,:,150:200], axis=(1,2))
range_std_elevation = np.std(out_ds.sel().topography__elevation[:,:,150:200], axis=(1,2))
basin_mean_elevation = np.mean(out_ds.sel().topography__elevation[:,:,0:150], axis=(1,2))
basin_std_elevation = np.std(out_ds.sel().topography__elevation[:,:,0:150], axis=(1,2))

ax1.plot(range_mean_elevation, color='darkred', zorder=3)
ax1.plot(range_mean_elevation+1*range_std_elevation, color='darkred', zorder=2)
ax1.plot(range_mean_elevation-1*range_std_elevation, color='darkred', zorder=2)
ax1.fill_between(np.arange(0,301), range_mean_elevation+1*range_std_elevation, range_mean_elevation-1*range_std_elevation, color='indianred', alpha=0.33, zorder=1)

ax2.plot(basin_mean_elevation, color='darkslategrey', zorder=3)
ax2.plot(basin_mean_elevation+1*basin_std_elevation, color='steelblue', zorder=2)
ax2.plot(basin_mean_elevation-1*basin_std_elevation, color='steelblue', zorder=2)
ax2.fill_between(np.arange(0,301), basin_mean_elevation+1*basin_std_elevation, basin_mean_elevation-1*basin_std_elevation, color='steelblue', alpha=0.33, zorder=1)


ax1.axis([0, 300, 0, ax1.axis()[3]])
ax1.set_xticklabels([])
ax1.set_ylabel('Elevation (m)')

ax2.axis([0, 300, ax2.axis()[2], ax2.axis()[3]])
ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(x*2e5/1e6))
ax2.xaxis.set_major_formatter(ticks_x)
ax2.set_xlabel('Time (Myrs)')
ax2.set_ylabel('Elevation (m)')


fig.subplots_adjust(top=0.975, bottom=0.155, left=0.225, right=0.95, wspace=0.2)

fig.savefig('figure_range+basin_mean_elevation.png', dpi=720)
fig.savefig('figure_range+basin_mean_elevation.pdf', dpi=720)

#%%=========================================================================%%#

fig = plt.figure(figsize=(7.0,8.0))
spec = fig.add_gridspec(6, 3, width_ratios = [1,1,1], height_ratios = [0.0,1,4,0.0,1,4], wspace=0.25)

time = 40e6
time_step = 0.4e6
mean_erosion_rate = np.zeros(150)
vmin = -0.0001
vmax = 0.00005
norm = mcolors.DivergingNorm(vmin=vmin, vmax=vmax, vcenter=0)

time1 = time
time2 = time
for i in range(6):
    for j in range(3):
        if (i==1 or i==4):
            
            ax = fig.add_subplot(spec[i,j])
        
            erosion_rate = out_ds.sel(out=time1).erosion__rate[0:201,0:150]
            mean_erosion_rate = np.zeros(150)
            for k in range(0, 150):     
              mean_erosion_rate[k] = np.mean(erosion_rate[:,k])
        
            P2 = ax.plot(np.zeros(150), color='k', ls='--')
            P1 = ax.plot(mean_erosion_rate, color='k')
            ax.fill_between(np.arange(0,150), mean_erosion_rate, where=(mean_erosion_rate<0), color='steelblue', alpha=0.66)
            ax.fill_between(np.arange(0,150), mean_erosion_rate, where=(mean_erosion_rate>0), color='indianred', alpha=0.66)
        
            ax.axis([0, 149, ax.axis()[2], ax.axis()[3]])
            ax.set_xticklabels([])
            ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(y*1e6))
            ax.yaxis.set_major_formatter(ticks_y)
            
            ax.set_title('Time: '+str(time1/1e6)+' Myrs', size=10)            
            
            time1 = time1 + time_step
            
        if (i==2 or i==5):
            
            ax = fig.add_subplot(spec[i,j])
            
            erosion_rate = out_ds.sel(out=time2).erosion__rate[0:201,0:150]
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

#fig.savefig('figure_basin_erosion+deposition_high-time-resolution.png', dpi=720)
#fig.savefig('figure_basin_erosion+deposition_high-time-resolution.pdf', dpi=720)

#%%=========================================================================%%#

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7,3.33))

time = 40e6
time_step = 2e6
j=0
for ax in axes.flat:
    
    # for gridx in range(0,150):
    #     basin_mean_t_elevation[gridx] = np.mean(out_ds.sel(out=time).topography__elevation[80:120,gridx])
    #     basin_std_t_elevation[gridx] = np.std(out_ds.sel(out=time).topography__elevation[80:120,gridx])
    
    basin_mean_t_elevation = np.mean(out_ds.sel(out=time).topography__elevation[60:140,0:149], axis=0)
    basin_std_t_elevation = np.std(out_ds.sel(out=time).topography__elevation[60:140,0:149], axis=0)
    basin_mean_t_flexure = np.mean(out_ds.sel(out=time, horizon=0e6).strati__elevation[60:140,0:149], axis=0)
    basin_std_t_flexure = np.std(out_ds.sel(out=time, horizon=0e6).strati__elevation[60:140,0:149], axis=0)

    ax.plot(basin_mean_t_elevation, color='darkslategrey', zorder=8)
    ax.plot(basin_mean_t_elevation+2*basin_std_t_elevation, color='steelblue', zorder=7)
    ax.plot(basin_mean_t_elevation-2*basin_std_t_elevation, color='steelblue', zorder=6)
    ax.fill_between(np.arange(0,149), basin_mean_t_elevation+2*basin_std_t_elevation, basin_mean_t_elevation-2*basin_std_t_elevation, color='steelblue', alpha=0.33, zorder=5)
    
    ax2 = ax.twinx()
    ax2.plot(basin_mean_t_flexure, color='darkred', zorder=4)
    ax2.plot(basin_mean_t_flexure+2*basin_std_t_flexure, color='indianred', zorder=3)
    ax2.plot(basin_mean_t_flexure-2*basin_std_t_flexure, color='indianred', zorder=2)
    ax2.fill_between(np.arange(0,149), basin_mean_t_flexure+2*basin_std_t_flexure, basin_mean_t_flexure-2*basin_std_t_flexure, color='indianred', alpha=0.33, zorder=1)
        
    ax.axis([0,148,0,400])
    ax2.axis([0,148,-4000,0])
    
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
        ax.set_ylabel('Elevation (m)')
    if j in [2,5]:
        ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(y*1e-3))
        ax2.yaxis.set_major_formatter(ticks_y)
        ax2.set_ylabel('Flexure (km)')
                
    ax.set_title('Time: ' + str(time/1e6) + ' Myrs', size=10)
    time = time + time_step
    j = j + 1

fig.subplots_adjust(top=0.925, bottom=0.155, left=0.1, right=0.925, wspace=0.1, hspace=0.3) 

#fig.savefig('figure_basin_transversal_elevation+flexure_low-time-resolution.png', dpi=720)
#fig.savefig('figure_basin_transversal_elevation+flexure_low-time-resolution.pdf', dpi=720)