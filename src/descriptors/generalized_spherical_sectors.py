''' 
/* Shrec 2
Marco Guerra

*/
'''

import numpy as np

# Computations of spherical sectors from a protein point cloud and a centroid

def which_gen_sector( p , centroid , nv , nh ):
    '''Find which of the sectors a point belongs to, wrt the centroid

    Params:
    p: numpy (3,1) vector of floats. The point in 3D space
    centroid: numpy (3,1) vector of floats. The centroid of the sphere in 3D space
    nv: int - How many subdivisions vertically (see picture). Split the angle from 0 to Pi in nv equal parts, and project vertically
    nh: int - How many subdivisions horizontally (see picture) Split the angle from 0 to 2*Pi in nh equal parts, and project horizontally

    Returns:
    Integer between 1 and nv*nh, corresponding to the region index

    If p == centroid, defaults to returning 1
    '''

    # The relative vector
    vect = p - centroid 

    norm = np.linalg.norm(vect)

    if  norm <= 1E-10:
        #raise ValueError("The point coincides with the centroid ")
        return 1

    # Must be normalized
    vect = vect / norm

    # Obtain the coordinates
    x, y, z = vect.ravel()

    # Find the vertical section
    i = 1
    while z < np.cos((i-1)*np.pi/nv):
        i += 1

    # just to make sure any numerical error does not result in inconsistencies
    if i > nv:
        i = nv

    # Find the horizontal section
    theta = np.arctan2(y,x) # gives an angle between -Pi and Pi

    # move it between 0 and 2Pi
    if theta < 0:
        theta += 2*np.pi


    j = 1
    while theta > 2*(j-1)*np.pi/nh:
        j += 1

    # just to make sure any numerical error does not result in inconsistencies
    if j > nh:
        j = nh

    return i * j

# TRY WITH 3,4
def std_which_sector( p, centroid ): 
    return which_gen_sector(p, centroid, 3, 4)

def gen_common_sector( simplex, centroid, nv, nh ):
    '''Find which common sector a list of vertices belongs to. Raise
    ValueError if it does not exist

    '''
    sectors = np.array([which_gen_sector(p, centroid, nv, nh) for p in simplex], dtype = int)
    unique_sec = np.unique(sectors)

    if unique_sec.shape[0] > 1:
        raise ValueError

    else:
        return unique_sec[0]

def std_common_sector(p, centroid):
    return gen_common_sector(p, centroid, 3, 4)


def gen_spherical_block_permutations(vec, B, nv, nh):
    """
    Given a flattened 2x4 matrix of blocks (each block has B entries),
    return all nv*nh permutations under cyclic column shifts and row swaps.
    
    Parameters:
        vec (list or np.ndarray): Flattened array of length 8*B.
        B (int): Size of each block (number of entries per matrix cell).
        
    Returns:
        List of np.ndarray: nv*nh permutations, each of shape (nv*nh*B,).
    """
    vec = np.asarray(vec)
    assert vec.size == nv*nh * B, "Input must be a flattened 2x4 matrix of blocks."
    
    # Reshape into (2 rows, 4 columns, B elements per block)
    mat = vec.reshape((nv, nh, B))
    
    permutations = []
    for shift in range(nh):
        # Shift columns by `shift`
        shifted = np.roll(mat, shift=-shift, axis=1)
        
        # Flatten to 1D
        #permutations.append(shifted.reshape(-1))

        for vShift in range(nv):
            # Add the row-shifted version
            flipped = np.roll(shifted, shift=-vShift, axis=0)  # shift rows
            permutations.append(flipped.reshape(-1))
    
    return permutations

    

    

    
    