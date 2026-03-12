from scipy.sparse import csr_matrix,find
import numpy as np
import MDAnalysis as mda
import scipy
import math
import networkx as nx
from scipy.sparse.linalg import matrix_power


def angle_between(H, O1, O2):
    v1 = H - O1
    v2 = O2 - O1
    return np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))

def directed_adjacency_matrix(dist,ang, coord_O, coord_H1, coord_H2, box):

    A_dist = get_adjacency_matrix_pbc(dist, coord_O, box)

    n = A_dist.shape[0]
    lower = ((-1)*ang) * np.pi / 180
    upper = ang * np.pi / 180

    def wrap(ref, vec):
        for d in range(3):
            delta = ref[d] - vec[d]
            if abs(delta) > box[d] / 2:
                vec[d] += box[d] if ref[d] >= vec[d] else -box[d]
        return vec

    for i in range(n):

        oxyg_1 = coord_O[i].copy()
        hyd_1  = wrap(oxyg_1, coord_H1[i].copy())
        hyd_2  = wrap(oxyg_1, coord_H2[i].copy())

        _, J, _ = find(A_dist[i, :])

        for j in J:

            oxyg_2 = wrap(oxyg_1, coord_O[j].copy())

            deg_1 = angle_between(hyd_1, oxyg_1, oxyg_2)
            deg_2 = angle_between(hyd_2, oxyg_1, oxyg_2)

            if not (lower <= deg_1 <= upper or lower <= deg_2 <= upper):
                A_dist[i, j] = 0

    A_dist.eliminate_zeros()

    return A_dist
    
def get_adjacency_matrix_pbc(dist, coord, box):
    """
    Returns the adjacency matrix with periodic boundary conditions
    """
    coord = np.squeeze(np.array(coord))

    N = np.shape(coord)[0]

    M = np.zeros((N,N))

    triu = np.triu_indices_from(M, k=1)

    self_distance_pbc = mda.lib.distances.self_distance_array(coord, box = box)

    M[triu] = self_distance_pbc
    M.T[triu] = self_distance_pbc

    D1 = M <= dist #boolean matrix whose entry {i,j} is True if the distance between node v_i and node v_j is less or equal than dist

    A = csr_matrix(D1*1)
    A = A - scipy.sparse.diags(A.diagonal())
    return A 
    
def truncated_communicability_all_nodes(adj: csr_matrix, B: float, K: int):
    N = adj.shape[0]
    communicabilities = np.zeros(N)
    A_transposed=adj.copy()
    A_transposed=A_transposed.transpose()
    # Start with k=0 term: identity matrix times e_i = e_i itself, sum = 1 per node
    comm_vectors = np.eye(N)  # dense, but for small N ok, otherwise sparse identity
    comm_sums_br = np.ones(N) # k=0 term is 1 for each node
    comm_sums_re = np.ones(N)
    comm_sums_br_nofact = np.ones(N) # k=0 term is 1 for each node
    comm_sums_re_nofact = np.ones(N)
    # A_power_v is the evolving (A^k) @ e_i vectors for all nodes
    A_power_v_br = comm_vectors.copy()
    A_power_v_re = comm_vectors.copy()
    Asym_power_v = comm_vectors.copy()
    Asym=adj+A_transposed
    Asym_orig=Asym.copy()
    Asym_orig=Asym_orig.toarray()
    for k in range(1, K+1):
        # Sparse matrix-matrix multiplication 
        #broadcaster
        A_prev=Asym_power_v.copy()#saving matrix for previous steps for neighbor search
        A_br_prev=A_power_v_br.copy()
        A_re_prev=A_power_v_re.copy()
        A_power_v_br = adj @ A_power_v_br
        A_power_v_br_nosl=A_power_v_br.copy()
        np.fill_diagonal(A_power_v_br_nosl, 0)
        sums_all_br = np.array(A_power_v_br.sum(axis=0)).ravel()# convert to 1D array
        self_loops_br = A_power_v_br.diagonal()
        factor_br=((B**(k)/math.factorial(k))*(sums_all_br-self_loops_br))
        fbr=((B**k)*(sums_all_br-self_loops_br)) 
        comm_sums_br+=factor_br
        comm_sums_br_nofact+=fbr
        #receiver
        A_power_v_re = A_transposed @ A_power_v_re
        A_power_v_re_nosl=A_power_v_re.copy()
        np.fill_diagonal(A_power_v_re_nosl, 0)
        sums_all_re = np.array(A_power_v_re.sum(axis=0)).ravel()  # convert to 1D array
        self_loops_re = A_power_v_re.diagonal()
        factor_re=((B**(k)/math.factorial(k))*(sums_all_re-self_loops_re))
        fre=((B**k)*(sums_all_re-self_loops_re))
        comm_sums_re+=factor_re
        comm_sums_re_nofact+=fre
        # This is what we get from normal directed NTC
        
        #missing
        Asym_power_v=Asym @ Asym_power_v
        Asym_noself=Asym_power_v.copy()
        np.fill_diagonal(Asym_noself, 0)
        if k!=1:
            Asym_noself = np.where((Asym_noself != 0) & (Asym_orig == 0),Asym_noself,Asym_noself)#tutto ciò che non è nella matrice originale,salto la prima per non ottenere 0
        A_power_br_re=A_power_v_br_nosl+A_power_v_re_nosl
        if k!=1:
            A_power_br_re = np.where((A_power_br_re != 0) & (Asym_orig == 0),A_power_br_re,A_power_br_re)
        np.fill_diagonal(A_power_br_re, 0)
        test=(A_power_br_re !=0 ) & (Asym_noself == 0)
        missing_matrix=np.where((Asym_noself !=0) & (A_power_br_re==0),Asym_noself,Asym_noself-A_power_br_re)
        missing_matrix=np.where(Asym_orig == 0, missing_matrix, 0)
        dorb=np.array(missing_matrix.sum(axis=0)).ravel()
    
        #obtained index and number of missing broken edges
        np.fill_diagonal(A_prev,0)
        neighbors=[np.nonzero(row)[0] for row in A_prev]# neighbors from each point (length k-1)
        kneighbors_dir_br=[np.nonzero(row)[0] for row in A_br_prev]#neighbors of distance k-1 from reference
        kneighbors_dir_re=[np.nonzero(row)[0] for row in A_re_prev]#neighbors of disrance k-1 from reference
        neighbors_dir_br=[np.nonzero(row)[0] for row in adj.toarray()]#first neighbors
        neighbors_dir_re=[np.nonzero(row)[0] for row in A_transposed.toarray()]#first neighbors
        missing_indexes=[np.nonzero(row)[0] for row in missing_matrix]  
        n_nodes=A_prev.shape[0] 
        results=[]
        for i in range(n_nodes):
            counts = []
            M = missing_indexes[i]  # missing indices for node i
            counts_br=0
            counts_re=0
            if M.size == 0:
                results.append(np.array([0,0]))
                continue 
            for m in M:
            # neighbors of reference node
                Ne = neighbors[i]
                for n in Ne:
                    bool_br=False
                    bool_re=False
                    if n in kneighbors_dir_br[i]:
                        bool_br=True
                    if n in kneighbors_dir_re[i]:
                        bool_re=True
                    if bool_br and bool_re:
                        continue
                    # Check edge directions: missing->neighbor or neighbor->missing
                    if m in neighbors_dir_re[n] and not bool_re:
                        # edge exists m->n
                        counts_re += 1
                    elif m in neighbors_dir_br[n] and not bool_br:
                        # edge existggs n->m
                        counts_br += 1
            results.append(np.array([counts_br,counts_re]))
        f=(B**k)/math.factorial(k)
        fnof=(B**k)
        res_arr=np.vstack(results)*f
        resnof=np.vstack(results)*fnof
        comm_sums_br+= res_arr[:,0]
        comm_sums_re+= res_arr[:,1]
        comm_sums_br_nofact+=resnof[:,0]
        comm_sums_re_nofact+=resnof[:,1]
    comm_sums_br_nofact-=np.ones(N)
    comm_sums_re_nofact-=np.ones(N)


    return comm_sums_br_nofact*100,comm_sums_re_nofact*100

def return_closed_loops(A):
    G = nx.from_scipy_sparse_array(A)
    
    n_edges = G.number_of_edges()    
    n,_  = np.shape(A)
        
    A2 = A@A
    
    n_nodes, _ = np.shape(A)
    range_nodes = np.arange(0, n_nodes)
    deg = G.degree
    degree = [deg[node] for node in range_nodes]
    f1 = [degree[i]*(degree[i]-1) for i in range(n_nodes)]
    F1 = sum(f1)/2   
    
    A3 = A2@A
    a3 = A3.diagonal().sum()
    F2 = a3/6
    
    A4 = A3@A
    m = n_edges
    a4 = A4.diagonal().sum()
    F5 = (a4 - 4*F1 - 2*m)/8
    
    f6 = [A3[i,i]*(degree[i]-2)/2 for i in range(n_nodes) if degree[i] > 2]
    F6 = sum(f6)
    
    A5 = A4@A
    a5 = A5.diagonal().sum()
    F8 = (1/10)*(a5 -30*F2 -10*F6)

    return F2,F5,F8

def write_HBScore(filename, HBbr, HBre):
    with open(filename, "a") as f:
        for br, re in zip(HBbr, HBre):
            f.write(f"{br:.6g} {re:.6g}\n")        
        f.write("\n")
