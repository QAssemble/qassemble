import numpy as np
import matplotlib.pyplot as plt
import sys, os, time
import gc
import logging
from mpi4py import MPI
from .Crystal import Crystal
# from .FTGrid import FTGrid
from .utility.DLR import DLR
from .utility.StagedHDF5 import load_saved_dataset, storage_subgroup
from .FLatDyn import *
from .FLatStc import *
from .FLocDyn import *
from .FLocStc import *
from .BLatDyn import *
from .BLatStc import *
from .BLocDyn import *
from .BLocStc import *

logger = logging.getLogger("QAssemble")

class CorrelationFunction(object):

    def __init__(self, cry : dict = None, ft : dict = None, c = 1.0, nodedict : dict = None):

        self.c = c
        self.niham = None
        self.green = None
        self.greenbare = None
        self.sigmah = None
        self.sigmaf = None
        self.sigmagwc = None
        self.zfactor = None
        self.sigmastc = None
        self.ham = None
        self.occ = None
        self.vbare = None
        self.pol = None
        self.w = None

        self.crystal = Crystal(cry=cry)
        self.dlr = DLR(ft)
        self.nodedict = nodedict

        # if os.path.exists('work'):
        #     pass
        # else:
        #     os.mkdir('work')

    def SCFCheck(self, mat1 : np.ndarray, mat2 : np.ndarray):

        check = 0
        tempmat = abs(mat1-mat2)
        check = tempmat.max()
        if self.nodedict is not None:
            check = MPI.COMM_WORLD.allreduce(check, op=MPI.MAX)
        return check

    def TightBinding(self, hopping : dict = None, onsite : dict = None, spin : bool = False, site : bool = False, valley : bool = False, hdf5file : str = 'glob.h5'):

        # file = h5py.File(fn+'.h5','w')
        # tb = file.create_group('tb')

        group = 'tb'
        errmessage = "missing input for tight binding calculation"
        if (hopping == None):
            logger.error(errmessage)
            sys.exit()
        # niham = NIHamiltonian(crystal=self.cry,hoppinglist=hoppinglist,onsitelist=onsitelist,hdf5file=tb)
        niham = NIHamiltonian(
            crystal=self.crystal,
            nodedict=self.nodedict,
            hopping=hopping,
            onsite=onsite,
            spin=spin,
            valley=valley,
            hdf5file=hdf5file,
            group=group,
        )
        self.niham = niham
        # file.close()

        return None

    def HartreeFock(self, itermax : int, mix : float, hopping : dict = None,mode : str = "FromScratch", onsite : dict = None, spin : bool = False, valley : bool = False, avalley : bool = False, site : bool = False, asite : bool = False, aferro : bool = False, loccoulomb : dict = None, nonloccoulomb : list = None, ohno : bool = False, jth : bool = False, ohnoyuka : bool = False, hdf5file : str = 'glob.h5', group : str = 'hf'):

        errmessage = "missing input for HF calculation"
        if (hopping==None):
            logger.error(errmessage)
            sys.exit()
        elif (loccoulomb==None):
            logger.error(errmessage)
            sys.exit()
        
        if (mode == 'FromScratch'):
            
            niham = NIHamiltonian(
                self.crystal,
                nodedict=self.nodedict,
                hopping=hopping,
                onsite=onsite,
                hdf5file=hdf5file,
                group=group,
            )
            vbare = VBare(
                crystal=self.crystal,
                nodedict=self.nodedict,
                orboption=loccoulomb,
                intamp=nonloccoulomb,
                ohno=ohno,
                jth=jth,
                ohnoyuka=ohnoyuka,
                hdf5file=hdf5file,
                group=group,
            )
            self.vbare = vbare

        elif (mode == 'Restart'):
            group = group + '_restart'
            niham = NIHamiltonian(
                self.crystal,
                nodedict=self.nodedict,
                hopping=hopping,
                onsite=onsite,
                hdf5file=hdf5file,
                group=group,
            )
            vbare = VBare(
                crystal=self.crystal,
                nodedict=self.nodedict,
                orboption=loccoulomb,
                intamp=nonloccoulomb,
                ohno=ohno,
                jth=jth,
                ohnoyuka=ohnoyuka,
                hdf5file=hdf5file,
                group=group,
            )
            self.vbare = vbare





        for iter in range(1, itermax+1):
            if iter==1:
                # onsite_temp = None
                # if self.crystal.ns == 2:
                #     onsite_temp = {}
                #     for js in range(self.crystal.ns):
                #         onsite_temp[js] = {}
                #         for iorb in range(len(self.crystal.find)):
                #             ii, m1 = self.crystal.FAtomOrb(iorb)
                #             if js == 0:
                #                 onsite_temp[js][(ii,m1)] = 1.0
                #             else:
                #                 onsite_temp[js][(ii,m1)] = -1.0 
                if mode == "FromScratch":
                    niham_temp = NIHamiltonian(
                        self.crystal,
                        nodedict=self.nodedict,
                        hopping=hopping,
                        onsite=onsite,
                        spin=spin,
                        valley=valley,
                        site=site,
                        aferro=aferro,
                        hdf5file=hdf5file,
                        group='test_hf',
                        avalley=avalley,
                        asite=asite,
                    )
                    hold = Hamiltonian(
                        crystal=self.crystal,
                        nodedict=self.nodedict,
                        ham=niham_temp.k,
                        beta=self.dlr.beta,
                        hdf5file=hdf5file,
                        group=group,
                    )
                elif mode == "Restart":
                    niham_temp = NIHamiltonian(
                        self.crystal,
                        nodedict=self.nodedict,
                        hopping=hopping,
                        onsite=onsite,
                        spin=spin,
                        valley=valley,
                        site=site,
                        aferro=aferro,
                        hdf5file=None,
                        group='test_hf',
                        avalley=avalley,
                        asite=asite,
                    )
                    read_hk = dict(hdf5file=hdf5file, group="hf",
                                   subgroup=storage_subgroup(Hamiltonian.__name__), dataset_name="hk")
                    if self.nodedict is None:
                        hk = load_saved_dataset(**read_hk)
                    else:
                        world = MPI.COMM_WORLD
                        hk, error = None, None
                        if world.Get_rank() == 0:
                            try:
                                hk = load_saved_dataset(**read_hk)
                            except Exception as exc:
                                error = exc
                        hk, error = world.bcast((hk, error), root=0)
                        if error is not None:
                            raise error
                        rank = self.nodedict["commk"].Get_rank()
                        loc_to_glob = self.nodedict["kloc2glob"][rank]
                        nk_local = len(loc_to_glob)
                        nk_global = len(self.crystal.kpoint)
                        if hk.shape[3] == nk_global:
                            hk = np.asfortranarray(
                                np.take(hk, [loc_to_glob[i] for i in range(nk_local)], axis=3)
                            )
                        elif hk.shape[3] != nk_local:
                            raise ValueError(
                                f"Restart Hamiltonian k-axis length {hk.shape[3]} does not match "
                                f"local nk {nk_local} or global nk {nk_global}."
                            )
                    hold = Hamiltonian(
                        crystal=self.crystal,
                        nodedict=self.nodedict,
                        ham=hk,
                        beta=self.dlr.beta,
                        hdf5file=hdf5file,
                        group=group,
                    )
                    
                    

                hartreeold = None
                fockold = None

            logger.debug(hold.occ)
            sigmah = SigmaHartree(
                crystal=self.crystal,
                nodedict=self.nodedict,
                occ=hold.occ,
                vbare=vbare.k,
                hdf5file=hdf5file,
                group=group,
            )
            sigmah.k = sigmah.Mixing(iter=iter,mix=mix,Fb=sigmah.k,Fm=hartreeold)
            if (iter % 50 == 0):
                sigmah.Save(f'sigh.{iter}')
            sigmaf = SigmaFock(
                crystal=self.crystal,
                nodedict=self.nodedict,
                occr=hold.occr,
                vbare=vbare.r,
                hdf5file=hdf5file,
                group=group,
            )
            sigmaf.k = sigmaf.Mixing(iter=iter,mix=mix,Fb=sigmaf.k,Fm=fockold)
            if (iter % 50 == 0):
                sigmaf.Save(f'sigf.{iter}')
            hnew = Hamiltonian(
                crystal=self.crystal,
                nodedict=self.nodedict,
                ham=niham.k,
                beta=self.dlr.beta,
                sigmah=sigmah.k,
                sigmaf=sigmaf.k,
                hdf5file=hdf5file,
                group=group,
            )
            # hnew = Hamiltonian(crystal=self.crystal,ham=niham.k,beta=self.ft.beta,sigmah=None,sigmaf=sigmaf,hdf5file=fn,group=group)
            if (iter % 50 == 0):
                hnew.Save(f'hk.{iter}')

            fcheck = self.SCFCheck(hnew.k,hold.k)
            mucheck = abs(hnew.mu-hold.mu)
            logger.info(f"iteration : {iter}\ncriteria : {fcheck}\nchemical potential : {hnew.mu}")
            if (fcheck<=1.0e-7)and(mucheck<=0.01):
                logger.info(f"Self-consistency is achived with {iter}-th")
                self.ham=hnew
                self.sigmaf = sigmaf
                self.sigmah = sigmah
                hnew.Save('hk',True)
                sigmah.Save('sigh')
                sigmaf.Save('sigf')
                del hnew, sigmah, sigmaf, hold
                # del hnew, sigmaf, hold
                gc.collect()
                break
            elif(iter==itermax):
                logger.info(f"Notice: Broadening schemes will be turned off from the {iter}-th iteration.")
                self.ham=hnew
                self.sigmaf = sigmaf
                self.sigmah = sigmah
                hnew.Save('hk',True)
                sigmah.Save('sigh')
                sigmaf.Save('sigf')
                del hnew, sigmah, sigmaf, hold
                # del hnew, sigmaf, hold
                gc.collect()
            else:
                # hnew.OccMixing(iter=iter, mix=mix, occkb = hnew.occk, occkm=hold.occk)
                hold=hnew
                hartreeold = sigmah.k
                fockold = sigmaf.k
                del sigmaf,sigmah,hnew
                # del sigmaf,hnew
                gc.collect()


    def GWApproximation(self, itermax : int, mix : float, hoppinglist : list = None, onsitelist : list = None, spin : bool = False, valley : bool = False, site : bool = False, aferro : bool = False, loccoulomb : dict = None, nonloccoulomb : list = None,ohno : bool = False, jth : bool = False, ohnoyuka : bool = False, hdf5file : str = 'glob.h5', group : str = 'gw'):

        errmessage = "missing input for GW calculation"
        if (hoppinglist==None):
            logger.error(errmessage)
            sys.exit()
        elif (loccoulomb==None):
            logger.error(errmessage)
            sys.exit()
        
        niham = NIHamiltonian(
            crystal=self.crystal,
            nodedict=self.nodedict,
            hopping=hoppinglist,
            onsite=onsitelist,
            hdf5file=hdf5file,
            group=group,
        )
        gbare = GreenBare(
            crystal=self.crystal,
            dlr=self.dlr,
            nodedict=self.nodedict,
            hamtb=niham.k,
            hdf5file=hdf5file,
            group=group,
        )
        vbare = VBare(
            crystal=self.crystal,
            nodedict=self.nodedict,
            orboption=loccoulomb,
            intamp=nonloccoulomb,
            ohno=ohno,
            jth=jth,
            ohnoyuka=ohnoyuka,
            hdf5file=hdf5file,
            group=group,
        )

        if self.nodedict is None:
            pol_mixer = Mixing()
            sig_mixer = Mixing()
        else:
            pol_mixer = Mixing(comm=MPI.COMM_WORLD)
            sig_mixer = Mixing(comm=MPI.COMM_WORLD)

        self.gw_object_times = []
        for iter in range(1,itermax+1):
            iter_timing = {"iter": iter}
            if iter == 1:
                # niham_temp = NIHamiltonian(crystal=self.crystal,hopping=hoppinglist,onsite=onsitelist,spin=spin, valley=valley, hdf5file=hdf5file,group='test')
                # niham_temp = NIHamiltonian(self.crystal,hopping=hoppinglist,onsite=onsitelist,spin=spin,aferro=aferro, valley=valley,site=site,hdf5file=hdf5file,group='test_gw')
                # gbare_temp = GreenBare(crystal=self.crystal,dlr=self.dlr,hamtb=niham_temp.k,hdf5file=hdf5file,group='test')
                t0 = time.perf_counter()
                gold = GreenInt(crystal=self.crystal,dlr=self.dlr,nodedict=self.nodedict,greenbare=gbare.kf,hdf5file=hdf5file,group=group)
                logger.info(f"Initial chemical potential : {gold.mu}")
                iter_timing["GreenInt_init"] = time.perf_counter() - t0
                gold.Save(f'gkf_ini')
                wold = 0
                # gbare.Save('gbare')

            logger.info("Density Matrix :")
            # logger.debug(gold.occ)
            logger.info(f"{gold.occ}")
            # print("Hartree calculation start")
            sigmah = SigmaHartree(
                crystal=self.crystal,
                nodedict=self.nodedict,
                occ=gold.occ,
                vbare=vbare.k,
                hdf5file=hdf5file,
                group=group,
            )
            sigmah.Save(f'sigmah.{iter}')
            # print("Hartree calculation finish")
            # print("Fock calculation start")
            sigmaf = SigmaFock(
                crystal=self.crystal,
                nodedict=self.nodedict,
                occr=gold.occr,
                vbare=vbare.r,
                hdf5file=hdf5file,
                group=group,
            )
            sigmaf.Save(f'sigmaf.{iter}')
            # print("Fock calculation finish")
            # print("Polarizability calculation start")
            t0 = time.perf_counter()
            pol = PolLat(crystal=self.crystal,dlr=self.dlr,nodedict=self.nodedict,green=gold.rt,hdf5file=hdf5file,group=group)
            iter_timing["Polarizability"] = time.perf_counter() - t0
            if iter == 1:
                pkfold = np.zeros_like(pol.kf)
            pol.kf = pol_mixer(iter=iter, mix=mix, Fnew=pol.kf, Fold=pkfold)
            pol.Save(f'pkf.{iter}')
            # print("Polarizability calculation finish")
            # print("Screened coulomb interaction calculation start")
            t0 = time.perf_counter()
            w = WLat(crystal=self.crystal,dlr=self.dlr,nodedict=self.nodedict,pol=pol.kf,vbare=vbare.k,c=self.c,hdf5file=hdf5file,group=group)
            iter_timing["WLat"] = time.perf_counter() - t0
            w.Save(f'wkf.{iter}')
            # w.Save(w.ckf,f'wckf.{iter}')
            # print("Screened coulomb interaction calculation finish")
            # print("GW self-energy calculation start")
            t0 = time.perf_counter()
            sigmagwc = SigmaGWC(crystal=self.crystal,dlr=self.dlr,nodedict=self.nodedict,green=gold.rt,wlat=w.crt,hdf5file=hdf5file,group=group)
            iter_timing["SigmaGW"] = time.perf_counter() - t0
            if iter == 1:
                ckfold = np.zeros_like(sigmagwc.kf)
            sigmagwc.kf = sig_mixer(iter=iter, mix=mix, Fnew=sigmagwc.kf, Fold=ckfold)
            sigmagwc.Save(f'sigmagwckf.{iter}')
            # print("GW self-energy calculation finish")
            # print("GW green's function calculation start")
            t0 = time.perf_counter()

            gnew = GreenInt(crystal=self.crystal,dlr=self.dlr,nodedict=self.nodedict,greenbare=gbare.kf,sigmah=sigmah.k,sigmaf=sigmaf.k,sigmagwc=sigmagwc.kf,hdf5file=hdf5file,group=group)
            iter_timing["GreenInt"] = time.perf_counter() - t0
            gnew.Save(f'gkf.{iter}')
            # print("GW green's function calculation start")
            self.gw_object_times.append(iter_timing)
            init_msg = ""
            if "GreenInt_init" in iter_timing:
                init_msg = f", GreenInt_init: {iter_timing['GreenInt_init']:.4f}s"
            logger.info(
                f"[GW timing][iter {iter}] GreenInt: {iter_timing['GreenInt']:.4f}s, "
                f"Polarizability: {iter_timing['Polarizability']:.4f}s, "
                f"WLat: {iter_timing['WLat']:.4f}s, "
                f"SigmaGW: {iter_timing['SigmaGW']:.4f}s{init_msg}"
            )
            fcheck = self.SCFCheck(gnew.kf,gold.kf)
            
            bcheck = self.SCFCheck(w.kf,wold)
            mucheck = abs(gnew.mu-gold.mu)

            logger.info(f"iteration : {iter} \nfcriteria : {fcheck} \nbcriteria : {bcheck} \nchemicalpotential : {gnew.mu+gnew.c}")
            # print(f"iteration : {iter} \nfcriteria : {fcheck} \nchemicalpotential : {gnew.mu}")

            if (iter > pol_mixer.npulay)and(fcheck <=1.0e-6)and(mucheck<=0.01)and(bcheck<=1.0e-4):
                logger.info(f"Self-consistency is achived with {iter}-th")
                self.green = gnew
                self.pol = pol
                self.w = w
                self.sigmagwc = sigmagwc
                self.sigmaf = sigmaf
                self.sigmah = sigmah
                gnew.Save('gkf',chem=True)
                sigmah.Save('sigmah')
                sigmaf.Save('sigmaf')
                sigmagwc.Save('sigmagwckf')
                pol.Save('pkf')
                w.Save('wkf')
                zfactor = ZFactor(
                    crystal=self.crystal,
                    nodedict=self.nodedict,
                    sigmagwc=sigmagwc,
                    hdf5file=hdf5file,
                    group=group,
                )
                sigmastc = SigmaStc(
                    crystal=self.crystal,
                    nodedict=self.nodedict,
                    sigmagwc=sigmagwc,
                    hdf5file=hdf5file,
                    group=group,
                )
                zfactor.Save('zfactor')
                sigmastc.Save('sigmastc')
                self.zfactor = zfactor
                self.sigmastc = sigmastc
                del niham, vbare, gbare, gnew, gold, sigmaf, sigmah, sigmagwc, pol, w, zfactor, sigmastc
                gc.collect()
                break
            elif (iter==itermax):
                logger.info(f"Notice: Broadening schemes will be turned off from the {iter}-th iteration.")
                self.green = gnew
                self.pol = pol
                self.w = w
                self.sigmagwc = sigmagwc
                self.sigmaf = sigmaf
                self.sigmah = sigmah
                zfactor = ZFactor(
                    crystal=self.crystal,
                    nodedict=self.nodedict,
                    sigmagwc=sigmagwc,
                    hdf5file=hdf5file,
                    group=group,
                )
                sigmastc = SigmaStc(
                    crystal=self.crystal,
                    nodedict=self.nodedict,
                    sigmagwc=sigmagwc,
                    hdf5file=hdf5file,
                    group=group,
                )
                zfactor.Save('zfactor')
                sigmastc.Save('sigmastc')
                self.zfactor = zfactor
                self.sigmastc = sigmastc
                gnew.Save('gkf',chem=True)
                sigmah.Save('sigmah')
                sigmaf.Save('sigmaf')
                sigmagwc.Save('sigmagwckf')
                pol.Save('pkf')
                w.Save('wkf')
                del niham, vbare, gbare, gnew, gold, sigmaf, sigmah, sigmagwc, pol, w, zfactor, sigmastc
                gc.collect()
            else:
                gold = gnew
                ckfold = sigmagwc.kf
                pkfold = pol.kf
                wold = w.kf

                del gnew, sigmah, sigmaf, sigmagwc, pol, w
                gc.collect()
