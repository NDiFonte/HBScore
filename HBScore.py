from HBScore_functions import *
import MDAnalysis as mda
import numpy as np
from scipy.sparse import csr_matrix, csc_matrix, find



topol="out.gro" #example structure file
traj="out.xtc"  #example trajectory file
dist_thresh=3.5 #O-O distance threshold
angle_thresh=30 #Angle threshold

#topology names
oxygen="name OW1"
hyd_1="name HW2"
hyd_2="name HW3"
Beta=0.01#beta to get contributions such as k1.k2k3 i.e. 2.0412
kmax=3  #where to truncate the calculation
savefile="out_hbscore.txt"


u=mda.Universe(topol,traj)
oxygen=u.select_atoms(oxygen)
hyd_1=u.select_atoms(hyd_1)
hyd_2=u.select_atoms(hyd_2)

for ts in u.trajectory:
    box=ts.dimensions
    oxpos=oxygen.positions
    hyd_2_pos=hyd_2.positions
    hyd_1_pos=hyd_1.positions
    A=directed_adjacency_matrix(dist_thresh,angle_thresh,oxpos,hyd_1_pos,hyd_2_pos,box)
    HBs_br,HBs_re=truncated_communicability_all_nodes(A,Beta,kmax)
    write_HBScore(savefile,HBs_br,HBs_re)
