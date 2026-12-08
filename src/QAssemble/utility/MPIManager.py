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
            return np.array(A, dtype=np.complex128, copy=True)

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
