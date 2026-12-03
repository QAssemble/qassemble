from mpi4py import MPI
from math import prod
import numpy as np
from .FFT import FFT

class MPIManager(object):

    def __init__(self, comm):


        self.mf = MPIFunction()
        self.comm = comm
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        if (self.rank == 0):
            print("Parallelization with MPI Start")

        self.mpidict = {}

    def Query(self, **kwargs):

        nprock = kwargs.get('nprock', 1)
        nprocf = kwargs.get('nprocf', 1)
        
        nk = kwargs['nk']
        nfermion = kwargs['nfermion']
        nboson = kwargs['nboson']
        shape = kwargs['shape']

        if nprock * nprocf != self.size:
            raise ValueError(f"nprock*nprocf = {nprock*nprocf} must equal MPI world size {self.size}")

        if (nk, nfermion, nboson, nprock, nprocf) in self.mpidict:
            return self.mpidict[(nk, nfermion, nboson, nprock, nprocf)]
        else:
            nodedict = {}

            fermiontemp = np.arange(nfermion)
            fchunk = np.array_split(fermiontemp, nprocf)
            submatrixfermion = [(chunk[0], chunk[-1]+1) for chunk in fchunk]
            nodedict['submatrixfermion'] = submatrixfermion
            floc = self.mf.FTLocalGlobal(submatrixfermion)
            
            
            bosontemp = np.arange(nboson)
            bosonchunk = np.array_split(bosontemp, nprocf)
            submatrixboson = [(chunk[0], chunk[-1]+1) for chunk in bosonchunk]
            nodedict['submatrixboson'] = submatrixboson
            bloc = self.mf.FTLocalGlobal(submatrixboson)

            kidx = self.rank // nprock
            fidx = self.rank % nprock

            commk = self.comm.Split(color=kidx, key = fidx)
            commfermion = self.comm.Split(color=fidx, key=kidx)
            commboson = self.comm.Split(color=fidx, key=kidx)

            # print(commk.Get_size(), commf.Get_size(), commtau.Get_size())

            self.fft = FFT(commk, shape)

            klocal = self.mf.KRCompositeIndex(self.fft.slicef)
            rlocal = self.mf.KRCompositeIndex(self.fft.sliceb)
            kloc2glob = self.mf.KRLocalGlobal(commk, klocal, shape)
            rloc2glob = self.mf.KRLocalGlobal(commk, rlocal, shape)

            # Store communicators
            nodedict['commk'] = commk
            nodedict['commfermion'] = commfermion
            nodedict['commboson'] = commboson

            # Store submatrix
            nodedict['submatrixk'] = self.fft.slicef
            nodedict['localshapek'] = self.fft.localshapef
            nodedict['submatrixr'] = self.fft.sliceb
            nodedict['localshaper'] = self.fft.localshapeb

            # Store FFT variables
            nodedict['fft'] = self.fft

            # Store local indices
            nodedict['kloc'] = klocal
            nodedict['rloc'] = rlocal
            nodedict['floc'] = floc
            nodedict['bloc'] = bloc

            # Store local to global indices
            nodedict['kloc2glob'] = kloc2glob
            nodedict['rloc2glob'] = rloc2glob
            nodedict['grid'] = shape

            self.mpidict[(nk, nfermion, nboson, nprock, nprocf)] = nodedict

            return nodedict

class MPIFunction():

    def FTLocalGlobal(self, submatrix):
        
        floc = {}

        for irank in range(len(submatrix)):
            floc[irank] = {}
            i = 0
            f = submatrix[irank]
            for ifreq in range(f[0], f[1]):
                floc[irank][i] = ifreq
                i += 1
        
        return floc

    def KRCompositeIndex(self, local_slice):

        idx = {}

        for rank, slices in local_slice.items():
            (x0, x1), (y0, y1), (z0, z1) = slices
            
            loc_idx = 0
            loc_dict = {}

            for z in range(z0, z1):
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        loc_dict[loc_idx] = [x, y, z]
                        loc_idx += 1

            idx[rank] = loc_dict

        return idx

    def KRLocalGlobal(self, comm : MPI.COMM_WORLD, local_slice, shape):
        mapping = {}
        for irank in range(comm.Get_size()):
            box = local_slice[irank]
            coords = np.asarray(list(box.values()), dtype=np.intp).reshape(-1, 3)
            indices = np.ravel_multi_index(coords.T, shape, order='F')
            mapping[irank] = dict(zip(box, indices.tolist()))
        return mapping

    def KRGlobal2Local(self, kidx : int, klocal2global : dict):

        for key, val in klocal2global.items():
            for key2, val2 in val.items():
                if (kidx == val2):
                    return [key, key2]

    def KRLocal2Global(self, klist : list, kloc : dict ):

        rank, local_index = klist

        return [rank, kloc[rank][local_index]]

    def KRLocal2List(self, klist : list, kloc : dict) -> list:

        rank, loc_idx = klist

        return [rank, kloc[rank][loc_idx]]

    def KRLocalOffset(self, rank : int, kloc : dict) -> tuple:

        coords = np.array(list(kloc[rank].values()), dtype=int)

        if coords.size == 0:
            return (0, 0, 0)

        return tuple(coords.min(axis=0))

    def KRIdx2Vec(self, rank, matin : np.ndarray, kloc : dict, localshapef : dict) -> np.ndarray:
        shape = localshapef[rank]
        size = prod(shape)
        if matin.shape != (size,):
            raise ValueError(f"KRIdx2Vec rank {rank}: expected a vector of length {size}, got {matin.shape}")
        return np.asarray(matin, dtype=np.complex128).reshape(shape, order='F')

    def KRVec2Idx(self, rank, matin : np.ndarray, kloc : dict) -> np.ndarray:
        size = len(kloc[rank])
        if matin.ndim != 3 or matin.size != size:
            raise ValueError(f"KRVec2Idx rank {rank}: expected a 3D box of size {size}, got {matin.shape}")
        return np.asarray(matin, dtype=np.complex128).reshape(-1, order='F')
