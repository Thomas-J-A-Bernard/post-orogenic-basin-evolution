"""
Created on Wed Mar 10 09:43:22 2021
@author: thomas
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines
from matplotlib import colors
import matplotlib.ticker as ticker

#%%=========================================================================%%#

def make_rgb_transparent(rgb, bg_rgb, alpha):
    return [alpha * c1 + (1 - alpha) * c2
            for (c1, c2) in zip(rgb, bg_rgb)]

#%%=========================================================================%%#

path = "/media/thomas/AE3F-A3C9/post-orogenic_basin-evolution/"
biscay = pd.read_csv(path+"Bay_of_Biscay.txt", sep=";", engine='python')
aquitaine = pd.read_csv(path+"Aquitaine_Basin.txt", sep=";", engine='python')
rhone = pd.read_csv(path+"Rhone_Fan.txt", sep=";", engine='python')
swiss = pd.read_csv(path+"Swiss_Molasse.txt", sep=";", engine='python')

#%%=========================================================================%%#

fig1 = plt.figure(figsize=(3.25,3.25))
ax = fig1.add_subplot(111)

cc1 = make_rgb_transparent(colors.to_rgb('darkslategrey'), (1,1,1), 0.66)

system = biscay
for i in range(system.index.start, system.index.stop):
    ax.plot((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,4], 's', mfc=cc1, mew=1.5, mec='darkslategrey', zorder=3)
    ax.errorbar((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,4], xerr=(system.iloc[i,0]-system.iloc[i,1])/2, yerr=system.iloc[i,5], ecolor='darkslategrey', capsize=3.5, capthick=1.5, zorder=2)
    rect = patches.Rectangle((system.iloc[i,1], system.iloc[i,4]-system.iloc[i,5]), system.iloc[i,0]-system.iloc[i,1], system.iloc[i,5]*2, facecolor='steelblue', alpha=0.33, zorder=1)
    ax.add_patch(rect)

cc2 = make_rgb_transparent(colors.to_rgb('darkgoldenrod'), (1,1,1), 0.66)

system = aquitaine
for i in range(system.index.start, system.index.stop):
    ax.plot((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,4], 's', mfc=cc2, mew=1.5, mec='darkgoldenrod', zorder=3)
    ax.errorbar((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,4], xerr=(system.iloc[i,0]-system.iloc[i,1])/2, yerr=system.iloc[i,5], ecolor='darkgoldenrod', capsize=3.5, capthick=1.5, zorder=2)
    rect = patches.Rectangle((system.iloc[i,1], system.iloc[i,4]-system.iloc[i,5]), system.iloc[i,0]-system.iloc[i,1], system.iloc[i,5]*2, facecolor='goldenrod', alpha=0.33, zorder=1)
    ax.add_patch(rect)

ax.axvline(x=23.03, color='darkred', linestyle='--', zorder=0)

legend = [patches.Patch(facecolor=make_rgb_transparent(colors.to_rgb('steelblue'), (1,1,1), 0.33), lw=1.5, edgecolor='darkslategrey', label='Bay of Biscay'),
          patches.Patch(facecolor=make_rgb_transparent(colors.to_rgb('goldenrod'), (1,1,1), 0.33), lw=1.5, edgecolor='darkgoldenrod', label='Aquitaine Basin'),
          lines.Line2D([0], [0], color='darkred', ls='--', label='Transition')]

ax.legend(handles=legend, loc='best', fancybox=False, framealpha=1, edgecolor='k')

ax.axis([biscay.iloc[0,1], biscay.iloc[3,0], 0, ax.axis()[3]])
ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(y*1e-3))
ax.yaxis.set_major_formatter(ticks_y)

ax.set_xlabel('Time (Ma)')
ax.set_ylabel('Sediment rate x10$^{3}$ (km$^{3}$.Ma$^{-1}$)')

ax.invert_xaxis()

fig1.tight_layout()
# fig1.savefig('figure_bay-of-bascay+aquitaine_sediment_rate.png', dpi=720)
# fig1.savefig('figure_bay-of-bascay+aquitaine_sediment_rate.pdf', dpi=720)

#%%=========================================================================%%#

fig2 = plt.figure(figsize=(3.25,3.25))
ax = fig2.add_subplot(111)

cc1 = make_rgb_transparent(colors.to_rgb('darkslategrey'), (1,1,1), 0.66)

system = rhone
sigma = 0.2
for i in range(system.index.start, system.index.stop):
    ax.plot((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,2], 's', mfc=cc1, mew=1.5, mec='darkslategrey', zorder=3)
    ax.errorbar((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,2], xerr=(system.iloc[i,0]-system.iloc[i,1])/2, yerr=system.iloc[i,2]*sigma, ecolor='darkslategrey', capsize=3.5, capthick=1.5, zorder=2)
    rect = patches.Rectangle((system.iloc[i,1], system.iloc[i,2]-system.iloc[i,2]*sigma), system.iloc[i,0]-system.iloc[i,1], system.iloc[i,2]*sigma*2, facecolor='steelblue', alpha=0.33, zorder=1)
    ax.add_patch(rect)

cc2 = make_rgb_transparent(colors.to_rgb('darkgoldenrod'), (1,1,1), 0.66)    

system = swiss
sigma = 0.6
for i in range(system.index.start, system.index.stop):
    ax.plot((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,2], 's', mfc=cc2, mew=1.5, mec='darkgoldenrod', zorder=3)
    ax.errorbar((system.iloc[i,0]+system.iloc[i,1])/2, system.iloc[i,2], xerr=(system.iloc[i,0]-system.iloc[i,1])/2, yerr=system.iloc[i,2]*sigma, ecolor='darkgoldenrod', capsize=3.5, capthick=1.5, zorder=2)
    rect = patches.Rectangle((system.iloc[i,1], system.iloc[i,2]-system.iloc[i,2]*sigma), system.iloc[i,0]-system.iloc[i,1], system.iloc[i,2]*sigma*2, facecolor='goldenrod', alpha=0.33, zorder=1)
    ax.add_patch(rect)

ax.axvline(x=5, color='darkred', linestyle='--', zorder=0)

legend = [patches.Patch(facecolor=make_rgb_transparent(colors.to_rgb('steelblue'), (1,1,1), 0.33), lw=1.5, edgecolor='darkslategrey', label='Rhone Delta'),
          patches.Patch(facecolor=make_rgb_transparent(colors.to_rgb('goldenrod'), (1,1,1), 0.33), lw=1.5, edgecolor='darkgoldenrod', label='Swiss Molasse'),
          lines.Line2D([0], [0], color='darkred', ls='--', label='Transition')]

ax.legend(handles=legend, loc='best', fancybox=False, framealpha=1, edgecolor='k')

ax.axis([swiss.iloc[0,1], 15, 0, ax.axis()[3]])
ticks_y = ticker.FuncFormatter(lambda y, pos: '{0:g}'.format(y*1e-3))
ax.yaxis.set_major_formatter(ticks_y)

ax.set_xlabel('Time (Ma)')
ax.set_ylabel('Sediment rate x10$^{3}$ (km$^{3}$.Ma$^{-1}$)')

ax.invert_xaxis()

fig2.tight_layout()
# fig2.savefig('figure_rhone-fan+swiss-molasse_sediment_rate.png', dpi=720)
# fig2.savefig('figure_rhone-fan+swiss-molasse_sediment_rate.pdf', dpi=720)