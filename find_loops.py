from HBScore_functions import *
import MDAnalysis as mda
import numpy as np
from scipy.sparse import csr_matrix, csc_matrix, find



topol="out.gro" #example structure file
traj="out.xtc"  #example trajectory file
dist_thresh=3.5 #O-O distance threshold
angle_thresh=30 #H-O-O Angle threshold

#topology names
oxygen="name OW1"
hyd_1="name HW2"
hyd_2="name HW3"

loop3=open(f"nloops_length_3.txt",'w')
loop4=open(f"nloops_length_4.txt",'w')
loop5=open(f"nloops_length_5.txt",'w')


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
    A_sym=A+A.T #summing to its transpose, you can't have loops without both directions of the edges
    # Get indices of elements not equal to 1
    mask = A_sym.data != 1    
    nloops3,nloops4,nloops5=return_closed_loops(A_sym)
    loop3.write(str(int(nloops3))+"\n")
    loop4.write(str(int(nloops4))+"\n")
    loop5.write(str(int(nloops5))+"\n")
    loop3.flush()
    loop4.flush()
    loop5.flush()
