import sys
from mpi4py import MPI
from math import prod
import numpy as np
from .FFT import FFT

class Node:
    def __init__(self, grid, nfermion=None, nboson=None, comm=None, nprock=1, nprocf=1):
        self.grid = tuple(grid)
        self.nk = prod(self.grid)
        self.parallel = comm is not None and comm.Get_size() > 1
        self.world = self.commk = self.commf = self.commb = self.fft = None
        self.fglob = self.bglob = self.flocal = self.blocal = None
        self._nfermion, self._nboson = nfermion, nboson

        if self.parallel:
            size = comm.Get_size()
            if nprock * nprocf != size:
                raise ValueError(f"nprock*nprocf = {nprock*nprocf} must equal MPI world size {size}")
            for kind, count in (("fermion", nfermion), ("boson", nboson)):
                if count is None or count < nprocf:
                    raise ValueError(f"{kind} node count {count} must be at least nprocf={nprocf}")

            self.world = comm
            f_group, k_group = divmod(comm.Get_rank(), nprock)
            self.commk = comm.Split(color=f_group, key=k_group)
            self.commf = self.commb = comm.Split(color=k_group, key=f_group)
            self.fft = FFT(self.commk, self.grid)

            self.kglob = self._global_indices(self.fft.slicef)
            self.rglob = self._global_indices(self.fft.sliceb)
            krank, frank = self.commk.Get_rank(), self.commf.Get_rank()
            self.klocal, self.rlocal = self.kglob[krank], self.rglob[krank]
            self._k_owner = np.full((self.nk, 2), -1, dtype=np.int64)
            for rank, indices in enumerate(self.kglob):
                self._k_owner[indices, 0] = rank
                self._k_owner[indices, 1] = np.arange(len(indices))
            self.kshape, self.rshape = self.fft.localshapef[krank], self.fft.localshapeb[krank]
            self.fglob = np.array_split(np.arange(nfermion, dtype=np.int64), nprocf)
            self.bglob = np.array_split(np.arange(nboson, dtype=np.int64), nprocf)
            self.flocal, self.blocal = self.fglob[frank], self.bglob[frank]
        else:
            self.klocal = self.rlocal = np.arange(self.nk, dtype=np.int64)
            self.kglob = self.rglob = [self.klocal]
            self.kshape = self.rshape = self.grid
        self.nk_local, self.nr_local = len(self.klocal), len(self.rlocal)

        if self.parallel:
            self._legacy = {
                "commk": self.commk,
                "commfermion": self.commf,
                "commboson": self.commb,
                "kloc2glob": dict(enumerate(self.kglob)),
                "rloc2glob": dict(enumerate(self.rglob)),
                "floc": dict(enumerate(self.fglob)),
                "bloc": dict(enumerate(self.bglob)),
            }
        else:
            self._legacy = {}

    @classmethod
    def serial(cls, grid):
        return cls(grid)

    def _global_indices(self, boxes):
        indices = []
        for rank in range(self.commk.Get_size()):
            coords = np.ix_(*(np.arange(start, stop, dtype=np.int64) for start, stop in boxes[rank]))
            flat = np.ravel_multi_index(coords, self.grid, order="F")
            indices.append(flat.ravel(order="F").astype(np.int64, copy=False))
        return indices

    def __getitem__(self, key):
        return self._legacy[key]

    def __contains__(self, key):
        return key in self._legacy

    def to_box(self, vector, space):
        if not self.parallel:
            return vector
        shape, size = {"k": (self.kshape, self.nk_local), "r": (self.rshape, self.nr_local)}[space]
        if vector.shape != (size,):
            raise ValueError(f"rank {self.world.Get_rank()}: expected {space} vector of length {size}, got {vector.shape}")
        return np.asarray(vector, dtype=np.complex128).reshape(shape, order="F")

    def from_box(self, box):
        if not self.parallel:
            return box
        return np.asarray(box, dtype=np.complex128).reshape(-1, order="F")

    def slice_kr(self, A, axis, space, *, global_first=False):
        """Slice a global axis, preferring local input when both lengths match."""
        if not self.parallel:
            return A

        indices = {"k": self.klocal, "r": self.rlocal}[space]
        size = A.shape[axis]
        if size == self.nk and (global_first or size != len(indices)):
            return np.asfortranarray(np.take(A, indices, axis=axis))
        if size == len(indices):
            return A
        raise ValueError(
            f"Expected {space}-axis length {len(indices)} (local) "
            f"or {self.nk} (global), got {size}."
        )

    def gather_kr(self, A, axis, space, root=0, *, order="F"):
        """Gather one array, or a tuple in one collective as for Hamiltonian H/Z."""
        if not self.parallel:
            return A

        packed = isinstance(A, tuple)
        if packed:
            arrays = A
        elif order == "C":
            arrays = (np.array(A, dtype=np.complex128, copy=True),)
        else:
            arrays = (np.asfortranarray(A, dtype=np.complex128),)

        indices = {"k": self.klocal, "r": self.rlocal}[space]
        shape = list(arrays[0].shape)
        if shape[axis] > len(indices):
            raise IndexError(f"{space}-axis length {shape[axis]} exceeds local size {len(indices)}.")
        indices = indices[:shape[axis]]
        shape[axis] = self.nk

        if packed:
            gathered = self.commk.gather((indices, *arrays), root=root)
            if self.commk.Get_rank() != root:
                return (None,) * len(arrays)
            outputs = tuple(np.empty(shape, dtype=np.complex128, order="F") for _ in arrays)
        else:
            gathered_idx = self.commk.gather(indices, root=root)
            gathered_mat = self.commk.gather(arrays[0], root=root)
            if self.commk.Get_rank() != root:
                return None
            gathered = zip(gathered_idx, gathered_mat)
            outputs = (np.zeros(shape, dtype=np.complex128),)

        indexer = [slice(None)] * len(shape)
        for idx, *values in gathered:
            indexer[axis] = idx
            for out, value in zip(outputs, values):
                out[tuple(indexer)] = value

        if packed:
            return outputs
        return outputs[0] if order == "C" else np.asfortranarray(outputs[0])

    def scatter_kr(self, A, axis, space, root=0):
        if not self.parallel:
            return A

        payload = None
        if self.commk.Get_rank() == root:
            indices = {"k": self.kglob, "r": self.rglob}[space]
            payload = [np.asfortranarray(np.take(A, idx, axis=axis)) for idx in indices]
        return np.asfortranarray(self.commk.scatter(payload, root=root))

    def gather_ft(self, A, ndim, kind):
        if not self.parallel:
            return A

        mat = np.asfortranarray(A, dtype=np.complex128)
        indices, _, comm = self.shard(kind)
        rank = comm.Get_rank()
        if mat.shape[-1] == ndim:
            return mat if rank == 0 else None
        if mat.shape[-1] != len(indices):
            raise ValueError(
                f"Expected FT-axis length {len(indices)} (local) or {ndim} (global), got {mat.shape[-1]}."
            )

        gathered_idx = comm.gather(indices, root=0)
        gathered_mat = comm.gather(mat, root=0)
        if rank != 0:
            return None

        matout = np.zeros((*mat.shape[:-1], ndim), dtype=np.complex128)
        for idx, rank_mat in zip(gathered_idx, gathered_mat):
            matout[..., idx] = rank_mat
        return np.asfortranarray(matout)

    def allreduce_ft(self, A, ndim, kind):
        if not self.parallel:
            return A

        mat = np.asfortranarray(A, dtype=np.complex128)
        indices, _, comm = self.shard(kind)
        if mat.shape[-1] == ndim:
            return mat
        if mat.shape[-1] != len(indices):
            raise ValueError(
                f"Expected FT-axis length {len(indices)} (local) or {ndim} (global), got {mat.shape[-1]}."
            )

        mat2d = np.ascontiguousarray(np.moveaxis(mat, -1, 0).reshape(len(indices), -1))
        temp = np.zeros((ndim, mat2d.shape[1]), dtype=np.complex128)
        temp[indices, :] = mat2d
        out = np.zeros_like(temp)
        comm.Allreduce(temp, out, op=MPI.SUM)
        matout = out.reshape((ndim,) + mat.shape[:-1])
        return np.asfortranarray(np.moveaxis(matout, 0, -1))

    def allreduce_k(self, A):
        if not self.parallel:
            return A

        matloc = np.ascontiguousarray(A, dtype=np.complex128)
        matout = np.zeros_like(matloc)
        self.commk.Allreduce(matloc, matout, op=MPI.SUM)
        return matout

    def locate_k(self, iglob):
        if not 0 <= iglob < self.nk:
            raise ValueError(f"Global k-index {iglob} is outside the grid.")
        if not self.parallel:
            return 0, iglob

        rank, iloc = self._k_owner[iglob]
        if rank < 0:
            raise ValueError(f"Global k-index {iglob} has no owner.")
        return int(rank), int(iloc)

    def abort(self, code=1):
        if self.parallel:
            return self.world.Abort(code)
        sys.exit(code)

    def shard(self, name):
        return {
            "k": (self.klocal, self.nk, self.commk),
            "r": (self.rlocal, self.nk, self.commk),
            "f": (self.flocal, self._nfermion, self.commf),
            "b": (self.blocal, self._nboson, self.commb),
        }[name]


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
            for key2 in range(len(val)):
                if kidx == val[key2]:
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
