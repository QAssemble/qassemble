"""Static fermionic lattice Hamiltonians, self-energies, and analysis tools."""
import copy
import itertools
import sys

import h5py
import matplotlib as mat
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
import scipy.optimize
from scipy.integrate import trapezoid

from .Crystal import Crystal
from .utility import Dyson
from .utility import Fourier
from .utility.Mixing import Mixing

# from .FLatDyn import SigGWC
# qapath = os.environ.get("QAssemble", "")
# sys.path.append(qapath + "/src/QAssemble/modules")
# import QAFort


class FLatStc(object):
    """Base operations for static fermionic lattice tensors."""

    def __init__(self, crystal: Crystal, mixing_method: str = "pulay", npulay: int = 5):
        """Initialize the object and prepare derived state."""

        self.crystal = crystal
        self._mixer = Mixing(method=mixing_method, npulay=npulay)

    def Inverse(self, mat: np.ndarray):
        """Return block-wise matrix inverses for the input tensor."""

        norb = mat.shape[0]
        ns = mat.shape[2]
        nrk = mat.shape[3]

        matinv = np.zeros((norb, norb, ns, nrk), dtype=np.complex128, order="F")

        for irk in range(nrk):
            for js in range(ns):
                matinv[:, :, js, irk] = np.linalg.inv(mat[:, :, js, irk])

        return matinv

    def K2R(self, matk: np.ndarray = None, rkgrid: list = None) -> np.ndarray:
        """Transform lattice data from reciprocal space to real space."""

        if rkgrid == None:
            rkgrid = self.crystal.rkgrid
        rkvec = self.crystal.kpoint

        norb = matk.shape[0]
        ns = matk.shape[2]
        nrk = matk.shape[3]

        tempmat = copy.deepcopy(matk)

        for irk in range(nrk):
            for js in range(ns):
                for iorb in range(norb):
                    for jorb in range(norb):
                        [a, m1] = self.crystal.FAtomOrb(iorb)
                        [b, m2] = self.crystal.FAtomOrb(jorb)

                        delta = self.crystal.basisf[a, :] - self.crystal.basisf[b, :]

                        phase = np.exp(2.0j * np.pi * np.dot(rkvec[irk], delta))

                        # matk[iorb,jorb,js,irk] *= phase
                        tempmat[iorb, jorb, js, irk] *= phase

        # matr = QAFort.fourier.flatstc_k2r(rkgrid, tempmat)
        matr = Fourier.FLatStcK2R(tempmat, rkgrid)

        return matr

    def R2K(self, matr: np.ndarray = None, rkgrid: list = None) -> np.ndarray:
        """Transform lattice data from real space to reciprocal space."""

        if rkgrid == None:
            rkgrid = self.crystal.rkgrid
        rkvec = self.crystal.kpoint

        norb = matr.shape[0]
        ns = matr.shape[2]
        nrk = matr.shape[3]

        matk = np.zeros((norb, norb, ns, nrk), dtype=np.complex128, order="F")
        tempmat = copy.deepcopy(matr)
        # matk = QAFort.fourier.flatstc_r2k(rkgrid, tempmat)
        matk = Fourier.FLatStcR2K(tempmat, rkgrid)

        for irk in range(nrk):
            for js in range(ns):
                for iorb in range(norb):
                    for jorb in range(norb):
                        [a, m1] = self.crystal.FAtomOrb(iorb)
                        [b, m2] = self.crystal.FAtomOrb(jorb)

                        delta = self.crystal.basisf[a, :] - self.crystal.basisf[b, :]
                        phase = np.exp(-2.0j * np.pi * np.dot(rkvec[irk], delta))

                        matk[iorb, jorb, js, irk] = matk[iorb, jorb, js, irk] * phase

        return matk

    def Band(
        self,
        energy: np.ndarray,
        fn: str = None,
        plotoption: bool = False,
        label: list = None,
    ):
        """Compute band energies along the configured k-point path."""

        norb = energy.shape[0]
        ns = energy.shape[2]
        nk = energy.shape[3]

        energyplot = np.zeros((norb, ns, nk), dtype=float)

        for ik in range(nk):
            for js in range(ns):
                for iorb in range(norb):
                    energyplot[iorb, js, ik] = energy[iorb, iorb, js, ik]
        if plotoption:
            if self.crystal.ns == 1:
                fig, ax = plt.subplots()
                ax.set_xlim(self.crystal.knode[0], self.crystal.knode[-1])
                ax.set_xticks(self.crystal.knode)
                if label == None:
                    pass
                else:
                    ax.set_xticklabels(label)
                for i in range(len(self.crystal.knode)):
                    ax.axvline(
                        x=self.crystal.knode[i],
                        linewidth=0.5,
                        color="r",
                        linestyle="--",
                    )
                for iorb in range(norb):
                    ax.plot(self.crystal.kdist, energyplot[iorb, 0, :].T, "k-")
                ax.set_ylabel("E (eV)")
                ax.set_title("Band")
                # plt.plot(energyplot.T[:,0,:])
                if fn == None:
                    plt.show()
                else:
                    plt.savefig(fn)
            else:
                up = energyplot[:, 0, :]
                down = energyplot[:, 1, :]
                plt.plot(up, "k-")
                plt.plot(down, "r-")
                if fn == None:
                    plt.show()
                else:
                    plt.savefig(fn)
        else:
            with open("band.dat", "w") as f:
                for js in range(ns):
                    for ik in range(nk):
                        linedata = [self.crystal.kdist[ik]] + energyplot[
                            :, js, ik
                        ].tolist()
                        line = " ".join(map(str, linedata))
                        f.write(line + "\n")

        return None

    def Diagonalize(self, matk: np.ndarray, eigvec: bool = False):
        """Diagonalize each matrix block in the supplied tensor."""

        nk = matk.shape[3]
        norb = matk.shape[0]
        ns = matk.shape[2]

        energy = np.zeros((norb, norb, ns, nk), dtype=float)
        evec = np.zeros((norb, norb, ns, nk), dtype=np.complex128)

        # if eigvec == False:
        #     for ik in range(nk):
        #         for js in range(ns):
        #             e = np.linalg.eigvalsh(matk[:,:,js,ik])
        #             energy[:,:,js,ik] = np.diag(e)
        #     return energy
        # else:
        #     for ik in range(nk):
        #         for js in range(ns):
        #             (e,v) = np.linalg.eigh(matk[:,:,js,ik])
        #             energy[:,:,js,ik] = np.diag(e)
        #             evec[:,:,js,ik] = v

        #     return energy, evec
        if eigvec == False:
            for ik in range(nk):
                for js in range(ns):
                    e, v, info = scipy.linalg.lapack.zheev(matk[:, :, js, ik])
                    energy[:, :, js, ik] = np.diag(e)
            return energy
        else:
            for ik in range(nk):
                for js in range(ns):
                    e, v, info = scipy.linalg.lapack.zheev(matk[:, :, js, ik])
                    energy[:, :, js, ik] = np.diag(e)
                    evec[:, :, js, ik] = v

            return energy, evec

    def Gaussian(self, x, mu, sigma=0.1):
        """Evaluate a Gaussian broadening kernel."""

        return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

    def DOS(
        self,
        hamr: np.ndarray = None,
        sigma: float = 0.1,
        kgrid: list = [20, 20, 20],
        plotoption: bool = False,
        emax: float = 10,
        emin: float = -10,
    ):
        """Compute the density of states on an energy grid."""

        print("***** DOS Calculation Start *****")
        norb = len(self.crystal.find)
        ns = self.crystal.ns
        if type(kgrid) == list:
            nk = kgrid[0] * kgrid[1] * kgrid[2]
            kpointtemp = np.array(
                list(
                    itertools.product(
                        np.linspace(0, 1, num=kgrid[2], endpoint=False),
                        np.linspace(0, 1, num=kgrid[1], endpoint=False),
                        np.linspace(0, 1, num=kgrid[0], endpoint=False),
                    )
                )
            )
            kpoint = np.fliplr(kpointtemp)
        elif type(kgrid) == np.ndarray:
            nk = len(kgrid)
            kpoint = kgrid

        print("***** Fourier transfrom R2K Start")
        hamk = self.R2KArb(hamr, kpoint)
        print("***** Fourier transfrom R2K Finish")
        print("***** Hamiltonian Diagonalization Start *****")
        (energy, eigvec) = self.Diagonalize(matk=hamk, eigvec=True)
        print("***** Hamiltonian Diagonalization Finish *****")
        emin = emin  # energy[0,0,0].min()
        emax = emax  # energy[-1,-1,0].max()
        energyrange = np.linspace(emin, emax, nk)
        # dos = np.zeros_like(energyrange)
        dos = np.zeros((norb, ns, nk), dtype=float)
        tempmat = np.zeros((norb, ns, nk), dtype=float)

        print("***** Gaussian Approach Start *****")
        for ik in range(nk):
            for js in range(ns):
                for iorb in range(norb):
                    e = energy[iorb, iorb, js, ik]
                    tempmat[iorb, js] += self.Gaussian(energyrange, e, sigma) / nk
        print("***** Gaussian Approach Finish *****")

        for ik in range(nk):
            for js in range(ns):
                tempmat2 = np.linalg.inv(eigvec[:, :, js, ik])
                # tempmat3 = np.array(np.dot(tempmat2,eigvec[:,:,js,ik]),dtype=float)
                D = np.diag(tempmat[:, js, ik])
                tempmat3 = eigvec[:, :, js, ik] @ (D @ tempmat2)
                for iorb in range(norb):
                    dos[iorb, js, ik] = tempmat3[iorb, iorb]
                # for jorb in range(norb):
                #     for iorb in range(norb):
                #         # dos[iorb,js,ik] = tempmat2[iorb,jorb]*tempmat[jorb,js,ik]*eigvec[jorb,iorb,js,ik]
                #         # dos[iorb,js,ik] = tempmat3[iorb,jorb]*tempmat[jorb,js,ik]
                #         dos[iorb,js,ik] = eigvec[jorb,iorb,js,ik]*tempmat[jorb,js,ik]*tempmat2[jorb,iorb]

        print(
            f"Integration gaussian : {trapezoid(self.Gaussian(energyrange,0),energyrange)}"
        )
        temp = 0
        for js in range(ns):
            for iorb in range(norb):
                temp += trapezoid(dos[iorb, js], energyrange)

        print(f"Integration dos : {temp}")
        if plotoption:
            fig, ax = plt.subplots()
            ax.set_xlim(energyrange[0], energyrange[-1])
            legend = []
            for js in range(ns):
                for iorb in range(norb):
                    ax.plot(energyrange, dos[iorb, js])
                    legend.append(iorb + 1)
            ax.legend(legend)
            ax.set_xlabel("E (eV)")
            ax.set_ylabel("DOS")
            plt.show()
        else:
            with open("dos.dat", "w") as f:
                for i in range(len(energyrange)):
                    f.write(f"{energyrange[i]}  {dos[i]}")
        print("***** DOS Calculation Finish *****")
        return None

    def Visualization(self, energy: np.ndarray, grid : list = None, fn: str = None):
        """Write visualization output for energy data on a regular grid."""

        if grid is None:
            grid = self.crystal.rkgrid
            kpoint = self.crystal.kpoint
        else:
            kpoint = self.crystal.KPoint(grid)

        # if grid[2] != 1:
        #     print("Energy surface for only 2D case")
        #     sys.exit()
        # else:
            
        norb = energy.shape[0]
        ns = energy.shape[2]
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        kx = kpoint[:, 0].reshape(
            grid[0], grid[1], grid[2]
        )
        ky = kpoint[:, 1].reshape(
            grid[0], grid[1], grid[2]
        )
        energy = energy.T
        energy = energy.reshape(
            grid[0],
            grid[1],
            grid[2],
            ns,
            norb,
            norb,
        )

        for js in range(ns):
            for iorb in range(norb):
                ax.plot_surface(
                    kx[:, :, 0], ky[:, :, 0], energy[:, :, 0, js, iorb, iorb]
                )

        ax.view_init(azim=-120, elev=0)
        ax.set_xlabel("kx")
        ax.set_ylabel("ky")
        ax.set_zlabel("Energy eV")
        if fn is None:
            plt.show()
        elif fn is not None:
            fig.savefig(fn)

        return None

    def Mixing(
        self, iter: int, mix: float, Fb: np.ndarray, Fm: np.ndarray
    ) -> np.ndarray:
        """Mix a new iterate with history from previous iterations."""
        if iter == 1:
            Fm = np.zeros_like(Fb)
        return self._mixer(iter=iter, mix=mix, Fnew=Fb, Fold=Fm)

    def ChemEmbedding(self, mu: float) -> np.ndarray:
        """Build the chemical-potential shift in the current basis."""

        norb = len(self.crystal.find)
        ns = self.crystal.ns
        nrk = len(self.crystal.kpoint)

        chem = np.zeros((norb, norb, ns, nrk), dtype=np.complex128, order="F")

        for irk in range(nrk):
            for js in range(ns):
                for iorb in range(norb):
                    chem[iorb, iorb, js, irk] = mu

        return chem

    def Dyson(self, mat1: np.ndarray, mat2: np.ndarray):
        """Solve the Dyson equation for the supplied objects."""

        # matout = QAFort.dyson.flatstc(mat1, mat2)
        return Dyson.FLatStc(mat1, mat2)

    # def Projection(self, matin: np.ndarray):

    #     norb = len(self.crystal.find)
    #     ns = self.crystal.ns
    #     norbc = self.crystal.fprojector.shape[1]
    #     nspace = self.crystal.fprojector.shape[3]

    #     matout = np.zeros((norbc, norbc, ns, nspace), dtype=np.complex128, order="F")

    #     for ispace in range(nspace):
    #         matout[..., ispace] = QAFort.projection.flatstc(
    #             matin, self.crystal.fprojector[..., ispace]
    #         )

    #     return matout

    # def Save(self, matin: np.ndarray, fn: str):

    #     norb = matin.shape[0]
    #     ns = matin.shape[2]
    #     nrk = matin.shape[3]

    #     # if os.path.exists('flatstc'):
    #     #     pass
    #     # else:
    #     #     os.mkdir("flatstc")
    #     # os.chdir("flatstc")
    #     with open(fn + ".txt", "w") as f:
    #         f.write("#iorb, jorb, is, ik, Re(F(k)), Im(F(k))\n")
    #         for irk in range(nrk):
    #             for js in range(ns):
    #                 for jorb in range(norb):
    #                     for iorb in range(norb):
    #                         f.write(
    #                             f"{iorb} {jorb} {js} {irk} {matin[iorb,jorb,js,irk].real} {matin[iorb,jorb,js,irk].imag}\n"
    #                         )
    #     # os.chdir("..")
    #     return None

    def R2KArb(self, matr: np.ndarray = None, kpoint: np.ndarray = None):  # R2KAny
        """Transform real-space data to arbitrary k-points."""

        # if self.crystal.kpath == None:
        #     print("Error, kpath doesn't generate")
        #     sys.exit()
        # kpoint = self.crystal.kpath
        norb = len(self.crystal.find)
        ns = self.crystal.ns
        nr = self.crystal.rkgrid[0] * self.crystal.rkgrid[1] * self.crystal.rkgrid[2]
        nk = len(kpoint)

        self.crystal.RVec()
        tempmat = copy.deepcopy(matr)
        matk = np.zeros((norb, norb, ns, nk), dtype=complex, order="F")

        for ik in range(nk):
            for js in range(ns):
                for jorb in range(norb):
                    for iorb in range(norb):
                        temp = 0
                        for ir in range(nr):
                            temp += tempmat[iorb, jorb, js, ir] * np.exp(
                                -2.0j * np.pi * (kpoint[ik] @ self.crystal.rvec[ir])
                            )
                        [a, m1] = self.crystal.FAtomOrb(iorb)
                        [b, m2] = self.crystal.FAtomOrb(jorb)
                        delta = self.crystal.basisf[a, :] - self.crystal.basisf[b, :]
                        phase = np.exp(-2.0j * np.pi * (kpoint[ik] @ delta))
                        matk[iorb, jorb, js, ik] = temp * phase

        return matk

    def HermitianCheck(self, matin: np.ndarray):
        """Report whether each matrix block is Hermitian."""

        norb = len(self.crystal.find)
        ns = self.crystal.ns
        nk = self.crystal.rkgrid[0] * self.crystal.rkgrid[1] * self.crystal.rkgrid[2]

        errmessage = "The matrix is not hermitian. Check the input file again"
        for ik in range(nk):
            for js in range(ns):
                for jorb in range(norb):
                    for iorb in range(norb):
                        err = matin[iorb, jorb, js, ik] - np.conjugate(
                            matin[jorb, iorb, js, ik]
                        )
                        if abs(err) > 1.0e-6:
                            print(errmessage)
                            sys.exit()
        return None

    def CheckGroup(self, filepath: str, group: str):
        """Ensure that the requested HDF5 group exists before writing."""

        with h5py.File(filepath, "r") as file:
            return group in file
        
    def SortKpoint(self, kp : np.ndarray, p1, p2):
        """Sort k-points along a selected reciprocal-space direction."""

        kx, ky = kp
        kx1, ky1 = p1
        kx2, ky2 = p2

        return (ky-ky1)*(kx2-kx1) - (kx-kx1)*(ky2-ky1) >= 0
    
    def KValley(self, kgrid : list = None):
        """Return valley-resolved k-point selections."""

        # grid = self.crystal.rkgrid
        if (kgrid is None):
            kgrid = self.crystal.rkgrid
        kplus = []
        kminus = []
        kpoint_temp=np.array(list(itertools.product(np.linspace(0,1,num=kgrid[2],endpoint=False),np.linspace(0,1,num=kgrid[1],endpoint=False),np.linspace(0,1,num=kgrid[0],endpoint=False))))
        kpoint=np.fliplr(kpoint_temp)
        bk = kpoint@self.crystal.bvec
        bk2 = bk.reshape((kgrid[0],kgrid[1],kgrid[2],3),order='F')

        for ik in range(len(bk)):
            kp = bk[ik]
            if self.SortKpoint(kp[0:2], (bk2[0, 0, 0, 0], bk2[0, 0, 0, 1]), (bk2[kgrid[0]-1, kgrid[1]-1, 0, 0],bk2[kgrid[0]-1, kgrid[1]-1, 0, 1])):
                kminus.append(ik)
            else:
                kplus.append(ik)

        return (kplus, kminus)


class H0(FLatStc):
    """Tight-binding Hamiltonian builder."""

    def __init__(
        self, crystal: Crystal = None, hopping: dict = None, onsite: dict = None, spin : bool = False, 
        ferro : bool = False, aferro : bool = False, valley: bool = False, avalley : bool = False, site : bool = False, 
        asite : bool = False, hdf5file: h5py.File = None, group: str = None,
    ):
        """Initialize the tight-binding Hamiltonian builder."""

        super().__init__(crystal)

        print("Non-interacting Hamiltonian Calculation Start")
        hopplist = []
        for orb, val in hopping.items():
            for t, lat in val.items():
                for r in lat:
                    hopplist.append([t, list(orb[0]), list(orb[1]), r])

        # print(hopplist)
        self.hopping = hopplist
        self.onsite = onsite
        self.hdf5file = hdf5file
        self.spin = spin
        self.asite = asite
        self.site = site
        self.ferro = ferro
        self.aferro = aferro
        self.group = group
        self.subgroup = self.__class__.__name__
        # print(self.onsite)
        self.k = None
        self.r = None
        # self.Hopping()
        # self.Onsite()

        self.Cal()
        if valley:
            self.Valley()
        
        if avalley:
            self.AntiValley()

        if hdf5file != None:
            self.Save()

        print("Non-interacting Hamiltonian Calculation Finish")

    def Cal(self):  # GenHam
        """Compute the primary array represented by this object."""

        norb = len(self.crystal.find)
        ns = self.crystal.ns
        nk = len(self.crystal.kpoint)
        kvec = self.crystal.kpoint

        h0k = np.zeros((norb, norb, ns, nk), dtype=np.complex128, order="F")
        tempmat = np.zeros(
            (norb, norb, ns, self.crystal.rkgrid[0], self.crystal.rkgrid[1], self.crystal.rkgrid[2]),
            dtype=np.complex128,
            order="F",
        )

        for js in range(ns):
            for hopp in self.hopping:
                tij = hopp[0]
                # iorb = hopp[1]
                # jorb = hopp[2]

                (a, m) = hopp[1]
                (b, mp) = hopp[2]
                iorb = self.crystal.FIndex([a, m])
                jorb = self.crystal.FIndex([b, mp])
                R = hopp[3]

                # tempmat[iorb,jorb,js,R[0],R[1],R[2]] += -tij
                if (iorb == jorb) and (R == [0, 0, 0]):
                    print("Wrong value entered, please check the input file")
                    sys.exit()
                else:
                    tempmat[iorb, jorb, js, R[0], R[1], R[2]] += -tij
                    tempmat[jorb, iorb, js, -R[0], -R[1], -R[2]] += -tij.conjugate()
                    # print(tij,iorb,jorb,R,tempmat[iorb,jorb,js,R[0],R[1],R[2]],tempmat[jorb,iorb,js,-R[0],-R[1],-R[2]])

                # 0 == -0

        if (self.spin): 
                tempmat[0,0,0,0,0,0] += 1
                tempmat[0,0,1,0,0,0] += -1
                tempmat[norb - 1,norb-1,0,0,0,0] += 1
                tempmat[norb - 1,norb-1,1,0,0,0] += -1

        if (self.aferro):
            tempmat[0, 0, 0, 0, 0, 0] += 1
            tempmat[0, 0, 1, 0, 0, 0] += -1
            tempmat[norb-1, norb-1, 0, 0, 0, 0] += -1
            tempmat[norb-1, norb-1, 1, 0, 0, 0] += 1

        if (self.site):
            for js in range(ns):
                tempmat[0, 0, js, 0, 0, 0] += 1     
                # tempmat[1, 1, js, 0, 0, 0] += 1
                # tempmat[norb, -2, norb - 2, js, 0, 0, 0] += 1
                tempmat[norb - 1, norb - 1, js, 0, 0, 0] += 1
                # for iorb in range(norb):
                #     if (iorb % 2 == 0):
                #         tempmat[iorb, iorb, js, 0, 0, 0] += 1
                #     else:
                #         tempmat[iorb, iorb, js, 0, 0, 0] += -1
        if (self.asite):
            for js in range(ns):
                tempmat[0, 0, js, 0, 0, 0] += 1     
                # tempmat[1, 1, js, 0, 0, 0] += 1
                # tempmat[norb, -2, norb - 2, js, 0, 0, 0] += -1
                tempmat[norb - 1, norb - 1, js, 0, 0, 0] += -1
        
        if self.onsite != None:
            for js, value in self.onsite.items():
                for orb, val in value.items():
                    iorb = self.crystal.FIndex(list(orb))
                    tempmat[iorb, iorb, js, 0, 0, 0] += val
        #           for js in range(ns):
        #               for orb, val in self.onsite.items():
        #                   iorb = self.crystal.FIndex(list(orb))
        #                   # jorb = self.crystal.FIndex(list(orb[1]))
        #                   tempmat[iorb,iorb,js,0,0,0] += val
        # print(tempmat[iorb,iorb,js,0,0,0],val)
        # for iorb in range(norb):
        #     tempmat[iorb,iorb,js,0,0,0] = +self.onsitelist[iorb]
        # Hermitian check
        tempmat = tempmat.reshape((norb, norb, ns, nk), order="F")
        self.r = tempmat
        h0k = self.R2K(tempmat)
        self.HermitianCheck(h0k)

        self.k = h0k

        return None

    def Save(self):
        """Persist calculated arrays to the configured HDF5 output group."""

        # if os.path.exists('h0_group'):
        #     pass
        # else:
        #     os.mkdir('h0_group')
        # os.chdir('h0_group')
        # os.chdir('work')

        # filepath = 'flatstc.h5'
        # groupname = 'h0_group'
        # with h5py.File(filepath,'a') as file:
        #     if self.CheckGroup(filepath,groupname):
        #         group = file[groupname]
        #     else:
        #         group=file.create_group(groupname)

        #     group.create_dataset('h0k',dtype=complex,data=self.k)
        # os.chdir('..')
        with h5py.File(self.hdf5file, "a") as file:
            if self.CheckGroup(self.hdf5file, self.group):
                tb = file[self.group]
                if self.subgroup in tb:
                    h0_group = tb[self.subgroup]
                else:
                    h0_group = tb.create_group(self.subgroup)
            else:
                tb = file.create_group(self.group)
                h0_group = tb.create_group(self.subgroup)
            h0_group.create_dataset("h0k", dtype=complex, data=self.k)
        # self.hdf5file.create_dataset('h0k',dtype=float,data=self.k)

        return None

    def Valley(self):
        """Apply valley ordering to the Hamiltonian data."""

        # kpoint = self.crystal.kpoint

        h0k = np.copy(self.k)
        norb = h0k.shape[0]
        ns = h0k.shape[2]
        nk = h0k.shape[3]
        # (norb, norb, ns, nk) = h0k.shape
        (kplus, kminus) = self.KValley()

        # for ik in range(nk):
        #     for js in range(ns):
        #         for iorb in range(norb):
        #             if (np.isclose(kpoint[ik], [2 / 3, 1 / 3, 0])).all():
        #                 h0k[iorb, iorb, js, ik] += 1.0
        #             if (np.isclose(kpoint[ik], [1 / 3, 2 / 3, 0])).all():
        #                 h0k[iorb, iorb, js, ik] += -1.0

        for ik in range(nk):
            for js in range(ns):
                if (ik in kplus):
                    h0k[0, 0, js, ik] += 1
                    h0k[1, 1, js, ik] += 1
                    h0k[norb-2, norb-2, js, ik] += 1
                    h0k[norb-1, norb-1, js, ik] += 1
                if (ik in kminus):
                    h0k[0, 0, js, ik] += -1
                    h0k[1, 1, js, ik] += -1
                    h0k[norb-2, norb-2, js, ik] += -1
                    h0k[norb-1, norb-1, js, ik] += -1
                        

        self.k = h0k
        self.r = self.K2R(h0k)

        return None
    
    def AntiValley(self):
        """Apply anti-valley ordering to the Hamiltonian data."""

        # kpoint = self.crystal.kpoint

        h0k = np.copy(self.k)
        norb = h0k.shape[0]
        ns = h0k.shape[2]
        nk = h0k.shape[3]
        # (norb, norb, ns, nk) = h0k.shape
        (kplus, kminus) = self.KValley()

        # for ik in range(nk):
        #     for js in range(ns):
        #         for iorb in range(norb):
        #             if (np.isclose(kpoint[ik], [2 / 3, 1 / 3, 0])).all():
        #                 h0k[iorb, iorb, js, ik] += 1.0
        #             if (np.isclose(kpoint[ik], [1 / 3, 2 / 3, 0])).all():
        #                 h0k[iorb, iorb, js, ik] += -1.0

        for ik in range(nk):
            for js in range(ns):
                if (ik in kplus):
                    h0k[0, 0, js, ik] += 1
                    h0k[1, 1, js, ik] += 1
                    h0k[norb-2, norb-2, js, ik] += -1
                    h0k[norb-1, norb-1, js, ik] += -1
                if (ik in kminus):
                    h0k[0, 0, js, ik] += -1
                    h0k[1, 1, js, ik] += -1
                    h0k[norb-2, norb-2, js, ik] += 1
                    h0k[norb-1, norb-1, js, ik] += 1
                        

        self.k = h0k
        self.r = self.K2R(h0k)

        return None




    # def Hopping(self):
    #     pass

    # def Onsite(self):
    #     pass


class SigH(FLatStc):
    """Hartree self-energy calculator."""

    def __init__(
        self,
        crystal: Crystal,
        occ=None,
        v: np.ndarray = None,
        hdf5file: str = "glob.h5",
        group: str = None,
    ):  # green -> occ
        """Initialize the Hartree self-energy calculator."""
        super().__init__(crystal)
        self.r = None
        self.k = None
        self.v = v
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        self.occ = occ

        print("Hartree Self-energy Calculation Start")
        self.Cal()
        # self.MakeDyn()
        print("Hartree Self-energy Calculation Finish")

    def Cal(self):
        """Compute the primary array represented by this object."""
        # v = self.v.k
        occ = self.occ
        # vk = self.v.Double2Quad(self.v.k)
        norbc = len(self.crystal.find)  # occk.shape[0]
        ns = self.crystal.ns  # occk.shape[2]
        nk = len(self.crystal.kpoint)  # occk.shape[3]
        norb = len(self.crystal.bind)  # v.shape[0]

        # onsite = self.R2K(self.onsiter)
        h = np.zeros((norbc, norbc, ns, nk), dtype=np.complex128, order="F")

        if self.crystal.ns != 1:
            #     for ik in range(nk):
            #         tempmat[...,ik] = self.crystal.OrbSpin2Composite(v[...,ik])

            # for ik in range(nk):
            #     for ind1 in range(norb*ns):
            #         nn1 = [0]*2
            #         ind1, [iorb,js] = self.crystal.indexing(norb*ns,2,[norb,ns],0,ind1,nn1)
            #         [iorbc1,iorbc2] = self.crystal.b2f[iorb]

            #         for ind2 in range(norb*ns):
            #             nn2 = [0]*2
            #             ind2, [jorb,ks] = self.crystal.indexing(norb*ns,2,[norb,ns],0,ind2,nn2)
            #             [iorbc3,iorbc4] = self.crystal.b2f[jorb]
            #             h[iorbc1,iorbc2,js,ik] += tempmat[ind1,ind2,0]*occ[iorbc4,iorbc3,ks]
            # for jk in range(nk):
            #     h[iorbc1,iorbc2,js,ik] += tempmat[ind1,ind2,0]*occ[iorbc4,iorbc3,ks,jk]/nk
            for ik in range(nk):
                for ind1 in range(norb * ns):
                    nn1 = [0] * 2
                    ind1, [iorb, js] = self.crystal.indexing(
                        norb * ns, 2, [norb, ns], 0, ind1, nn1
                    )
                    [a, [m1, m2]] = self.crystal.BAtomOrb(iorb)
                    iorbc1 = self.crystal.FIndex([a, m1])
                    iorbc2 = self.crystal.FIndex([a, m2])
                    for ind2 in range(norb * ns):
                        nn2 = [0] * 2
                        ind2, [jorb, ks] = self.crystal.indexing(
                            norb * ns, 2, [norb, ns], 0, ind2, nn2
                        )
                        [b, [m3, m4]] = self.crystal.BAtomOrb(jorb)
                        iorbc3 = self.crystal.FIndex([b, m3])
                        iorbc4 = self.crystal.FIndex([b, m4])
                        # h[iorbc1,iorbc2,js,ik] += vk[iorbc1,iorbc3,iorbc4,iorbc2,js,ks,0]*occ[iorbc4,iorbc3,ks]
                        h[iorbc1, iorbc2, js, ik] += (
                            self.v[iorb, jorb, js, ks, 0] * occ[iorbc4, iorbc3, ks]
                        )

        else:
            if self.crystal.soc == True:
                C = 1
                # for ik in range(nk):
                #     for iorb in range(norb):
                #         iorbc1,iorbc2 = self.crystal.b2f[iorb]
                #         for jorb in range(norb):
                #             iorbc3, iorbc4 = self.crystal.b2f[jorb]
                #             # gtemp = np.zeros((norbc,norbc,1),dtype=np.complex64)
                #             # for jk in range(nk):
                #             #     gtemp[iorbc4,iorbc3,0] += g0kt[iorbc4,iorbc3,0,0,-1]
                #             h[iorbc1,iorbc2,0,ik] += v[iorb,jorb,0,0,0]*occ[iorbc4,iorbc3,0]*C #1/nk*gtemp[iorbc4,iorbc3,0]*C
                for ik in range(nk):
                    for ind1 in range(norb * ns):
                        nn1 = [0] * 2
                        ind1, [iorb, js] = self.crystal.indexing(
                            norb * ns, 2, [norb, ns], 0, ind1, nn1
                        )
                        [a, [m1, m2]] = self.crystal.BAtomOrb(iorb)
                        iorbc1 = self.crystal.FIndex([a, m1])
                        iorbc2 = self.crystal.FIndex([a, m2])
                        for ind2 in range(norb * ns):
                            nn2 = [0] * 2
                            ind2, [jorb, ks] = self.crystal.indexing(
                                norb * ns, 2, [norb, ns], 0, ind2, nn2
                            )
                            [b, [m3, m4]] = self.crystal.BAtomOrb(jorb)
                            iorbc3 = self.crystal.FIndex([b, m3])
                            iorbc4 = self.crystal.FIndex([b, m4])
                            h[iorbc1, iorbc2, js, ik] += (
                                self.v[iorb, jorb, js, ks, 0]
                                * occ[iorbc4, iorbc3, ks]
                                * C
                            )

            else:
                C = 2
                # for ik in range(nk):
                #     for iorb in range(norb):
                #         iorbc1,iorbc2 = self.crystal.b2f[iorb]
                #         for jorb in range(norb):
                #             iorbc3, iorbc4 = self.crystal.b2f[jorb]
                #             h[iorbc1,iorbc2,0,ik] += v[iorb,jorb,0,0,0]*occ[iorbc4,iorbc3,0]*C
                #             # for jk in range(nk):
                #             #     h[iorbc1,iorbc2,0,ik] += v[iorb,jorb,0,0,0]*occ[iorbc4,iorbc3,0,jk]/nk*C
                for ik in range(nk):
                    for ind1 in range(norb * ns):
                        nn1 = [0] * 2
                        ind1, [iorb, js] = self.crystal.indexing(
                            norb * ns, 2, [norb, ns], 0, ind1, nn1
                        )
                        [a, [m1, m2]] = self.crystal.BAtomOrb(iorb)
                        iorbc1 = self.crystal.FIndex([a, m1])
                        iorbc2 = self.crystal.FIndex([a, m2])
                        for ind2 in range(norb * ns):
                            nn2 = [0] * 2
                            ind2, [jorb, ks] = self.crystal.indexing(
                                norb * ns, 2, [norb, ns], 0, ind2, nn2
                            )
                            [b, [m3, m4]] = self.crystal.BAtomOrb(jorb)
                            iorbc3 = self.crystal.FIndex([b, m3])
                            iorbc4 = self.crystal.FIndex([b, m4])
                            # h[iorbc1,iorbc2,js,ik] += vk[iorbc1,iorbc3,iorbc4,iorbc2,js,ks,0]*occ[iorbc4,iorbc3,ks]*C
                            h[iorbc1, iorbc2, js, ik] += (
                                self.v[iorb, jorb, js, ks, 0]
                                * occ[iorbc4, iorbc3, ks]
                                * C
                            )

        self.k = h  # +onsite
        self.r = self.K2R(h)

        return None

    def Save(self, fn: str):
        """Persist calculated arrays to the configured HDF5 output group."""

        # os.chdir('work')

        # filepath = 'flatstc.h5'
        # groupname = 'sigh'
        # with h5py.File(filepath,'a') as file:
        #     if self.CheckGroup(filepath,groupname):
        #         group = file[groupname]
        #     else:
        #         group=file.create_group(groupname)

        #     group.create_dataset(fn,dtype=complex,data=self.k)
        # os.chdir('..')
        with h5py.File(self.hdf5file, "a") as file:
            if self.CheckGroup(self.hdf5file, self.group):
                group = file[self.group]
                if self.subgroup in group:
                    sigh = group[self.subgroup]
                else:
                    sigh = group.create_group(self.subgroup)
            else:
                group = file.create_group(self.group)
                sigh = group.create_group(self.subgroup)
            sigh.create_dataset(fn, dtype=complex, data=self.k)

        return None


class SigF(FLatStc):
    """Fock self-energy calculator."""

    def __init__(
        self,
        crystal: Crystal,
        occr=None,
        v: np.ndarray = None,
        hdf5file: str = "glob.h5",
        group: str = None,
    ):  # green -> occ
        """Initialize the Fock self-energy calculator."""
        super().__init__(crystal)
        self.r = None
        self.k = None
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        # self.green = green
        self.occr = occr
        self.v = v

        print("Fock Self-energy Calculation Start")
        self.Cal()
        print("Fock Self-energy Calculation Finish")
        # self.MakeDyn()

    def Cal(self):
        """Compute the primary array represented by this object."""

        # g0rt = self.green.glatrt
        occr = self.occr
        # vr = self.v.Double2Quad(self.v.r)

        norbc = len(self.crystal.find)
        ns = occr.shape[2]
        nr = occr.shape[3]
        norb = len(self.crystal.bind)

        fr = np.zeros((norbc, norbc, ns, nr), dtype=np.complex128, order="F")

        # for ir in range(nr):
        #     for js in range(ns):
        #         for iorb in range(norb):
        #             [iorbc1,iorbc4] = self.crystal.b2f[iorb]
        #             for jorb in range(norb):
        #                 [iorbc2,iorbc3] = self.crystal.b2f[jorb]
        #                 fr[iorbc1,iorbc3,js,ir] = -occr[iorbc4,iorbc2,js,ir]*vr[iorb,jorb,js,js,ir]
        for ir in range(nr):
            for ind1 in range(norb * ns):
                nn1 = [0] * 2
                ind1, [iorb, js] = self.crystal.indexing(
                    norb * ns, 2, [norb, ns], 0, ind1, nn1
                )
                [a, [m1, m4]] = self.crystal.BAtomOrb(iorb)
                iorbc1 = self.crystal.FIndex([a, m1])
                iorbc4 = self.crystal.FIndex([a, m4])
                for ind2 in range(norb * ns):
                    nn2 = [0] * 2
                    ind2, [jorb, ks] = self.crystal.indexing(
                        norb * ns, 2, [norb, ns], 0, ind2, nn2
                    )
                    [b, [m3, m2]] = self.crystal.BAtomOrb(jorb)
                    iorbc3 = self.crystal.FIndex([b, m3])
                    iorbc2 = self.crystal.FIndex([b, m2])
                    if js == ks:
                        # fr[iorbc1,iorbc2,js,ir] += -occr[iorbc4,iorbc3,js,ir]*vr[iorbc1,iorbc3,iorbc2,iorbc4,js,ks,ir]
                        fr[iorbc1, iorbc2, js, ir] += (
                            -occr[iorbc4, iorbc3, js, ir]
                            * self.v[iorb, jorb, js, ks, ir]
                        )

                        # fr[iorbc1,iorbc2,js,ir] += -occr[iorbc3,iorbc4,js,ir]*vr[iorbc1,iorbc3,iorbc2,iorbc4,js,ks,ir]

        fk = self.R2K(fr)

        self.r = fr
        self.k = fk
        del fr, occr
        return None

    def Save(self, fn: str):
        """Persist calculated arrays to the configured HDF5 output group."""

        # os.chdir('work')

        # filepath = 'flatstc.h5'
        # groupname = 'sigf'
        # with h5py.File(filepath,'a') as file:
        #     if self.CheckGroup(filepath,groupname):
        #         group = file[groupname]
        #     else:
        #         group=file.create_group(groupname)

        #     group.create_dataset(fn,dtype=complex,data=self.k)
        # os.chdir('..')
        with h5py.File(self.hdf5file, "a") as file:
            if self.CheckGroup(self.hdf5file, self.group):
                group = file[self.group]
                if self.subgroup in group:
                    sigf = group[self.subgroup]
                else:
                    sigf = group.create_group(self.subgroup)
            else:
                group = file.create_group(self.group)
                sigf = group.create_group(self.subgroup)
            sigf.create_dataset(fn, dtype=complex, data=self.k)

        return None


class H(FLatStc):
    """Interacting Hamiltonian and occupation calculator."""

    def __init__(
        self,
        crystal: Crystal,
        h0: np.ndarray = None,
        beta: float = None,
        sigh: np.ndarray = None,
        sigf: np.ndarray = None,
        sigmac: np.ndarray = None,
        z : np.ndarray = None,
        mu: float = None,
        hdf5file: str = "glob.h5",
        group: str = None,
    ):
        """Initialize the interacting Hamiltonian calculator."""
        super().__init__(crystal)

        self.occ = None
        self.occk = None
        self.occr = None
        self.h0 = np.array(h0, dtype=np.complex128, order="F", copy=True)
        self.sigh = sigh
        self.sigf = sigf
        self.sigmac = sigmac
        self.z = z
        self.beta = beta
        self.k = None
        self.r = None
        self.kmu0 = None
        self.mu = 0
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        # self.muold = mu
        print("Hamiltonian with Self-energy Calculation Start")
        self.CalMu0()
        if mu is None:
            self.SearchMu()
        else:
            self.mu = mu
            self.UpdateMu()
        print("Hamiltonian with Self-energy Calculation Finish")

    def CalMu0(self) -> np.ndarray:
        """Compute the chemical potential for the non-interacting reference."""

        norb = len(self.crystal.find)
        ns = self.crystal.ns
        nrk = len(self.crystal.kpoint)

        tempmat = np.array(self.h0, dtype=np.complex128, order="F", copy=True)

        if self.sigh is not None:
            tempmat += self.sigh

        if self.sigf is not None:
            tempmat += self.sigf

        if self.sigmac is not None:
            if self.z is None:
                raise ValueError("Dynamic self-energy provided without corresponding z-factor.")

            sigma = self.sigmac
            eigval, eigvec = self.Diagonalize(self.z, True)
            tempmat += sigma

            for ik in range(nrk):
                for js in range(ns):
                    diag_vals = np.diag(eigval[:, :, js, ik])
                    if np.any((diag_vals < 0.0) | (diag_vals > 1.0)):
                        raise ValueError(f"Z-factor eigenvalues outside [0, 1]: {diag_vals}")

                    sqrt_diag = np.sqrt(diag_vals)
                    transform = eigvec[:, :, js, ik]
                    inv_transform = np.linalg.inv(transform)
                    dressing = transform @ (np.diag(sqrt_diag) @ inv_transform)
                    block = tempmat[:, :, js, ik]
                    tempmat[:, :, js, ik] = dressing @ block @ dressing

        self.zmat = self.z if self.z is not None else self.ChemEmbedding(1.0)
        self.hkmu0 = np.array(tempmat, dtype=np.complex128, order="F", copy=True)
        return None

    def NumOfE(self, mu: float) -> np.ndarray:
        """Evaluate the electron count at a trial chemical potential."""

        norb = len(self.crystal.find)
        ns = self.crystal.ns
        nk = len(self.crystal.kpoint)

        energy = self.Diagonalize(self.hkmu0 - mu * self.zmat)

        Ne = 0

        for ik in range(nk):
            for js in range(ns):
                for iorb in range(norb):
                    Ne += 1 / (
                        1 + np.exp(energy[iorb, iorb, js, ik] * self.beta)
                    )

        Ne /= nk
        N = self.crystal.nume

        return N - Ne

    def SearchMu(self):
        """Find the chemical potential matching the target electron count."""

        energy = self.Diagonalize(self.hkmu0)
        norb = energy.shape[0]
        mumin = energy[0, 0].min() - 1000
        mumax = energy[norb - 1, norb - 1].max() + 1000

        nmin = self.NumOfE(mumin)
        nmax = self.NumOfE(mumax)
        if (nmin < 0) or (nmax > 0):
            print("Chemical potential is out of the bisection range")
            sys.exit()
        sol = scipy.optimize.brentq(self.NumOfE, mumin, mumax)
        # try:
        #     sol = scipy.optimize.brentq(self.NumOfE,mumin,mumax)
        # except:
        #     sol = scipy.optimize.newton(self.NumOfE,0,tol=10**(-10))
        self.mu = sol

        self.UpdateMu()
        return None

    def Occ(self) -> np.ndarray:
        """Compute occupation matrices from eigenvalues and eigenvectors."""

        norb = len(self.crystal.find)
        ns = self.crystal.ns
        nrk = len(self.crystal.kpoint)

        # energy = self.Diagonalize(self.hk)

        occk = np.zeros((norb, norb, ns, nrk), dtype=np.complex128, order="F")
        occ = np.zeros((norb, norb, ns), dtype=np.complex128, order="F")
        tempmat = np.zeros((norb, norb), dtype=float, order="F")

        energy, eigvec = self.Diagonalize(self.k, True)
        for irk in range(nrk):
            for js in range(ns):
                for iorb in range(norb):
                    tempmat[iorb, iorb] = 1 / (
                        np.exp(energy[iorb, iorb, js, irk] * self.beta) + 1
                    )
                # occk[:,:,js,irk] = np.dot(eigvec[:,:,js,irk],np.dot(tempmat,np.linalg.inv(eigvec[:,:,js,irk])))
                occk[:, :, js, irk] = np.dot(
                    eigvec[:, :, js, irk],
                    np.dot(tempmat, scipy.linalg.inv(eigvec[:, :, js, irk])),
                )

            occ += occk[..., irk]

        occ /= nrk

        self.occ = occ
        self.occk = occk
        self.occr = self.K2R(occk)

        return None

    def UpdateMu(self) -> np.ndarray:
        """Recompute Green-function data after updating the chemical potential."""

        ham = self.hkmu0 - self.mu * self.zmat
        hamr = self.K2R(ham)
        self.k = ham
        self.r = hamr
        self.Occ()

        return None

    def Save(self, fn: str, chem: bool = False):
        """Persist calculated arrays to the configured HDF5 output group."""
        # os.chdir('work')

        # filepath = 'flatstc.h5'
        # groupname = 'sigh'
        # with h5py.File(filepath,'a') as file:
        #     if self.CheckGroup(filepath,groupname):
        #         group = file[groupname]
        #     else:
        #         group=file.create_group(groupname)

        #     group.create_dataset(fn,dtype=complex,data=self.k)
        # os.chdir('..')
        with h5py.File(self.hdf5file, "a") as file:
            if self.CheckGroup(self.hdf5file, self.group):
                group = file[self.group]
                if self.subgroup in group:
                    ham = group[self.subgroup]
                else:
                    ham = group.create_group(self.subgroup)
            else:
                group = file.create_group(self.group)
                ham = group.create_group(self.subgroup)
            if chem:
                ham.create_dataset("mu", dtype=float, data=self.mu)
            ham.create_dataset(fn, dtype=complex, data=self.k)

        return None
    
    def OccMixing(self, iter : int = None, mix : float = None, occkb : np.ndarray = None, occkm : np.ndarray = None) -> np.ndarray:
        """Mix occupation matrices across self-consistency iterations."""

        norb = occkb.shape[0]
        ns = occkb.shape[2]
        nk = occkb.shape[3]
        
        occnew = np.zeros((norb, norb, ns),dtype=np.complex128, order="F")
        occknew = self.Mixing(iter=iter, mix=mix, Fb=occkb, Fm=occkm)

        for ik in range(nk):
            occnew += occknew[..., ik]

        occnew = occknew/nk
        occrnew = self.K2R(occknew)

        self.occ = occnew
        self.occk = occknew
        self.occr = occrnew

        return None

class HamiltonianAB(FLatStc):
    """Adapter for mapping Hamiltonians between indexed k-space formats."""

    def __init__(self, crystal: Crystal):
        """Initialize the object and prepare derived state."""
        super().__init__(crystal)

        glob = h5py.File('../../glob_dat/global.dat', 'r')
        self.i_kerf = glob['full_space']['gw']['i_kref'][:]
        self.kpt_latt = glob['combasis_fermion']['kpt_latt'][:]
        self.nbndf = glob['full_space']['gw']['nbndf'][:]
        self.n_omega = glob['full_space']['gw']['n_omega'][:]
        self.n3 = glob['full_space']['hf_n3'][:]
        glob.close()

    def KI2KF(self):
        """Handle k i2 k f operations."""
        
        tempmat = np.zeros((self.nbndf[0], self.nbndf[0], self.n3[0], len(self.kpt_latt), self.crystal.ns), dtype=np.complex128, order='F')

        glob = h5py.File('../../glob_dat/global.dat', 'r')

        for js in range(self.crystal.ns):
            for iw in range(self.n3[0]):
                for ik in range(len(self.kpt_latt)):
                    kidx = self.i_kerf[ik]
                    name = 'hf_w_'+str(iw+1)+'_k_'+str(kidx)
                    tempmat[...,iw,ik, js] = glob['full_space'][name][:]
        glob.close()

        self.k = tempmat
        self.r = self.K2R(self.k)

        return None
    
class Z(FLatStc):
    """Static quasiparticle renormalization calculator."""

    def __init__(self, crystal : Crystal, sigmac : np.ndarray = None, beta : np.float64 = None, hdf5file : str = 'glob.h5',group : str = None):
        """Initialize the object and prepare derived state."""

        super().__init__(crystal)

        self.sigmac = sigmac
        self.beta = beta
        self.r = None
        self.k = None
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__

        print("Z-factor Calculation Start")
        self.Cal()
        print("Z-factor Calculation Finish")

    def Cal(self):
        """Compute the primary array represented by this object."""

        norb, _, ns, nk, nomega = self.sigmac.shape

        iw = 1j * self.beta / (2.0 * np.pi)

        tempmat = np.zeros((norb, norb, ns, nk), dtype=np.complex128, order='F')

        for jorb in range(norb):
            for iorb in range(norb):
                if (iorb == jorb):
                    tempmat[iorb, jorb, :, :] = 1.0 + iw * (
                        self.sigmac[iorb, jorb, ..., 0] 
                        - np.conjugate(self.sigmac[jorb, iorb, ..., 0])
                    )
                else:
                    tempmat[iorb, jorb, :, :] = + iw * (
                        self.sigmac[iorb, jorb, ..., 0] 
                        - np.conjugate(self.sigmac[jorb, iorb, ..., 0])
                    )

        z = self.Inverse(tempmat)
        self.k = z
        self.r = self.K2R(z)
        del z, tempmat

        return None
    
    def Save(self, fn: str, obj : np.ndarray = None):
        """Persist calculated arrays to the configured HDF5 output group."""

        with h5py.File(self.hdf5file,'a') as file:
            if self.CheckGroup(self.hdf5file,self.group):
                group = file[self.group]
                if self.subgroup in group:
                    sigmac = group[self.subgroup]
                else:
                    sigmac = group.create_group(self.subgroup)
            else:
                group = file.create_group(self.group)
                sigmac = group.create_group(self.subgroup)
            

            if obj != None:
                sigmac.create_dataset(fn,dtype=complex,data=obj)
            else:
                sigmac.create_dataset(fn,dtype=complex,data=self.k)

        return None


class SigStc(FLatStc):
    """Static self-energy extractor."""

    def __init__(self, crystal : Crystal, sigmac : np.ndarray = None, beta : np.float64 = None, hdf5file : str = 'glob.h5',group : str = None):
        """Initialize the object and prepare derived state."""

        super().__init__(crystal)

        self.sigmac = sigmac
        self.beta = beta
        self.r = None
        self.k = None
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__

        print("Static Self-energy Calculation Start")
        self.Cal()
        print("Static Self-energy Calculation Finish")
    
    def Cal(self):
        """Compute the primary array represented by this object."""

        norb, _, ns, nk, nomega = self.sigmac.shape

        tempmat = np.zeros((norb, norb, ns, nk), dtype=np.complex128, order='F')

        for jorb in range(norb):
            for iorb in range(norb):
                tempmat[iorb, jorb] = 1/2 * (
                    self.sigmac[iorb, jorb, ..., 0]
                    + np.conjugate(self.sigmac[jorb, iorb, ..., 0])
                )
        
        self.k = tempmat
        self.r = self.K2R(tempmat)

        del tempmat
        
        return None
    
    def Save(self, fn: str, obj : np.ndarray = None):
        """Persist calculated arrays to the configured HDF5 output group."""

        with h5py.File(self.hdf5file,'a') as file:
            if self.CheckGroup(self.hdf5file,self.group):
                group = file[self.group]
                if self.subgroup in group:
                    sigmac = group[self.subgroup]
                else:
                    sigmac = group.create_group(self.subgroup)
            else:
                group = file.create_group(self.group)
                sigmac = group.create_group(self.subgroup)
            

            if obj != None:
                sigmac.create_dataset(fn,dtype=complex,data=obj)
            else:
                sigmac.create_dataset(fn,dtype=complex,data=self.k)

        return None
