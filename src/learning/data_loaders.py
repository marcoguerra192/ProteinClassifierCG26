## DataLoader class for on-the-fly augmentation

import numpy as np

from numpy.random import randint

import torch

from torch.utils.data import Dataset

from src.descriptors.spherical_sectors import spherical_block_permutations
from src.descriptors.dodecahedron import gen_dodecahedron_block_permutations



class SphericalSectorsPermutation():

    def __init__(self, Block_Size):

        self.permutations = spherical_block_permutations( np.arange(8*Block_Size) , Block_Size)

    def transform(self, x):
        '''Function for on-the-fly augmentation via spherical sectors
        '''

        # choose a random permutation
        rand_ind = randint(0,8)

        perm = self.permutations[rand_ind]
        
        return x[perm]


class DodecahedralPermutation():
    '''Function for on-the-fly augmentation via dodecahedrall sectors
    '''
    def __init__(self, Block_Size):

        self.permutations = gen_dodecahedron_block_permutations(Block_Size)

    def transform(self, x):
        # choose a random permutation
        rand_ind = randint(0,60)
        perm = self.permutations[rand_ind]
        
        return x[perm]


class AugmentationDataSet(Dataset):
    ''' Class to load the data and provide optional on-the-fly augmentation
    '''

    def __init__(self, X_aug, X_static, y, augmentation=None):

        self.X_aug = X_aug
        self.X_static = X_static

        if (X_aug is None and X_static is None):

            raise ValueError('No data')

        if not (X_aug is None or X_static is None):

            if X_aug.shape[0] != X_static.shape[0]:

                raise ValueError('The two datasets must have the same number of rows')
        
        self.y = y

        self.augmentation = augmentation
        

    def __len__(self):
        if self.X_aug is not None:
            
            return len(self.X_aug)

        else:
            return len(self.X_static)

    def __width__(self):

        width = 0
        if self.X_aug is not None:
            width += self.X_aug.shape[1]

        if self.X_static is not None:
            width += self.X_static.shape[1]

        return width

    def __getitem__(self, idx):

        row = []

        if self.X_aug is not None:

            X_aug = self.X_aug[idx]

            if self.augmentation is not None:

                X_aug = self.augmentation( X_aug )

            X_aug = torch.tensor( X_aug , dtype=torch.float32 )
            row.append(X_aug)

        if self.X_static is not None:

            X_static = self.X_static[idx]

            X_static = torch.tensor( X_static , dtype=torch.float32 )
            row.append(X_static)

        row = torch.cat(row, dim=0) 

        label = torch.tensor(self.y[idx], dtype=torch.long)

        return row, label

        