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
                                 NoErosionHistory,
                                 Bedrock,
                                 BareRockSurface,
                                 UniformSedimentLayer,
                                 Sea,
                                 MarineSedimentTransport,
                                 Flexure,
                                 StratigraphicHorizons,
                                 TotalErosion)
from fastscape_custom_functions import VariableTwoBlockUplift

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
U = np.zeros((1601))
U[0:801] = 3e-4

# define parameter of the landscape model
in_ds = xsimlab.create_setup(
    model=landscape_model,
    clocks={
        'time': np.arange(0, 80e6+5e4, 5e4),
        'out': np.arange(0, 80e6+2e5, 2e5),
    },
    master_clock='time',
    input_vars={
        'grid__shape': ('shape_yx', [201, 201]),
        'grid__length': ('shape_yx', [4e5, 4e5]),
        'boundary__status': ('border', ['fixed_value', 'core', 'looped', 'looped']),
        'var_uplift':{
                'x_position': 150,
                'uplift_rate_left': 0.,
                'uplift_rate_right': ('time', U),
                'gradient_left': 1.,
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
            'freeze_time': ('horizon', np.arange(0, 20e6+1e6, 1e6))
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
                'spl__chi',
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

#%%=========================================================================%%#

fig = plt.figure(figsize=(7.0,8.0))
spec = fig.add_gridspec(6, 3, width_ratios = [1,1,1], height_ratios = [0.0,1,4,0.0,1,4], wspace=0.25)

time = 40e6
time_step = 0.2e6
mean_erosion_rate = np.zeros(150)
for i in range(2):
    for j in range(3):
    
        ax = fig.add_subplot(spec[i*3+1,j])
    
        erosion_rate = out_ds.sel(out=time).erosion__rate[0:201,0:150]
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
        
        ax.set_title('Time: '+str(time/1e6)+' Myrs', size=10)
        time = time+time_step

time = 40e6
time_step = 0.2e6
vmin = -0.0001
vmax = 0.0001
norm = mcolors.DivergingNorm(vmin=vmin, vmax=vmax, vcenter=0)
for i in range(2):
    for j in range(3):
        ax = fig.add_subplot(spec[i*3+2,j])
    
        erosion_rate = out_ds.sel(out=time).erosion__rate[0:201,0:150]
        E1 = ax.imshow(erosion_rate, vmin=vmin, vmax=vmax, cmap='RdBu_r', norm=norm)
        ticks_x = ticker.FuncFormatter(lambda x, pos: '{0:g}'.format(round(x/(150-1)*4e5*1e-3),1))
        ax.xaxis.set_major_formatter(ticks_x)
        ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(round(y/(201-1)*4e5*1e-3),1))
        ax.yaxis.set_major_formatter(ticks_y)
        
        if i==0:
            ax.set_xticklabels([])
        if i==1:
            ax.set_xlabel('Distance (km)')
        if j==0:
            ax.set_ylabel('Distance (km)')
        
        time = time+time_step

fig.subplots_adjust(top=0.975, bottom=0.155, left=0.1, right=0.95)   

cax = fig.add_axes([0.1, 0.07, 0.85, 0.020])
CB = fig.colorbar(E1, label='Erosion (m.Myrs$^{-1}$)', cax=cax, orientation='horizontal')
labels = np.around(CB.get_ticks()*1e6)
CB.ax.set_xticklabels(labels)

plt.savefig('figure_basin_post-orogenic_erosion_small_timestep.png', dpi=1200)
plt.savefig('figure_basin_post-orogenic_erosion_small_timestep.pdf', dpi=1200)
