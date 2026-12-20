from scipy.interpolate import interp1d as interp1d
import numpy as np
import os
import sys

from .PCMigdal import Migdal as pcmigdal
sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        'PCMigdal/'
    )
)

class migdal():
    def dP_dDeltaE(self, DeltaE, method='ibe'):
        #DeltaE - electron kinetic + bound energy in eV
        #q_e - initial electron momentum in nuclear frame in eV
        return 0.0
        
        
#uses migdal probability dP_dDeltaE(q_e, E_e), calculated at q_e = 1 eV and assumes dipole scaling holds
class migdal_dipole(migdal):
    #This function takes a data file with deltaE in the first column, and migdal
    #probability in the second. It assumes energy units in eV and migdal probability normalized at q_e = 1 eV
    def __load_dP(self,datafile):
        migdal_prob_data = np.genfromtxt(datafile, delimiter=',')
        
        x = list(zip(*migdal_prob_data))[0]
        y = list(zip(*migdal_prob_data))[1]
        
        prob_interp = interp1d(x, y, bounds_error=False, fill_value=0, kind='linear')
        
        self._dP = prob_interp
        
        return
        
    def __init__(self, datafile, directory='./'):            
        self.__load_dP(os.path.join(directory, datafile))
        return
        
    def dP_dDeltaE(self, DeltaE, q_e):
        #DeltaE - electron kinetic + bound energy in eV
        #q_e - initial electron momentum in nuclear frame in eV
        return (q_e**2)*self._dP(DeltaE)
        
#uses the code of peter cox et al. to compute semi-inclusive migdal rates
class migdal_pcmigdal(migdal):
    def __init__(self, element, A):
        self.element = element
        self.pcmig = pcmigdal.Migdal(element)
        self.A = A
        self.threshold = None
        
        self.m_hydrogen = 939*1e6 #hydrogen mass in eV
        self.m_electron = 0.511*1e6 #electron mass in eV
        self.alpha = 1.0/137
        
        self.dP_dDeltaE = np.vectorize(self._dP_dDeltaE)
        
        return
        
    #threshold - semi-inclusive threshold in keV
    def set_threshold(self, threshold):
        self.threshold=threshold
        
        cur_dir = os.getcwd()
        os.chdir(
            os.path.join(
                os.path.dirname(__file__),
                'PCMigdal/'
            )
        )
        
        self.pcmig.load_total_probabilities(inclusive=True, e_threshold=threshold)
        self.pcmig.load_probabilities(inclusive=True, e_threshold=threshold)
        
        os.chdir(cur_dir)
        
        return 
        
    def _dP_dDeltaE(self, DeltaE, q_e):
        #DeltaE - electron kinetic + bound energy in eV
        #q_e - initial electron momentum in nuclear frame in eV
        
        if self.threshold is None:
            print("for pcmigdal you must first set semi-inclusive threshold with set_threshold()")
            return -1.0
        
        v = q_e/self.m_electron
        
        #their calculations take a min v/c of 1e-5
        if v < 1e-5:
            return 0.0
        
        Enr = 0.5*self.A*self.m_hydrogen*v**2
        
        Enr_keV = Enr*1e-3
        DeltaE_keV = DeltaE*1e-3
        # ~ Ee = DeltaE - self.hydrogen_energy # transformation to DeltaE isnt really doable here without tedious
        
        acc = 0
        for orbital in self.pcmig.orbitals:
            orbname = orbital[0]
            binding_energy = orbital[1]
            Ee = DeltaE_keV - binding_energy

            if Ee < 5.6e-1: #skip orbitals that are below threshold. The min kinetic energy they calculate is 5.6e-1 keV for semi-inclusive ionization
                continue
                
            acc += self.pcmig.dpI1([[np.log(Ee), np.log(v)]], orbital=orbname)[0]
        
        return acc*1e-3 #convert from keV^{-1} to eV^{-1}

    
        
    
    
#analytic hytogen migdal probs from cox et al 2612.14006
class migdal_hydrogen(migdal):
    def __init__(self):
        #unitful things
        self.a_0 = 0.00026817273272284085 #eV^{-1}
        self.alpha = 1/137
        self.c = 1
        
        self.m_hydrogen = 939*1e6 #hydrogen mass in eV
        self.m_electron = 0.511*1e6 #electron mass in eV
        
        self.mom_hartree = 1/a_0
        self.speed_hartree = alpha*c
        self.E_hartree = 27.211 #eV
        self.hydrogen_energy = 13.60 #eV
        
    def k_elec(self, p, v, c_theta_lab):
        return np.sqrt(p**2 + v**2 - 2*v*p*c_theta_lab)

    def phi_migdal(self, k, v):
        return np.arctan(k+v) + np.arctan(k-v)
        
    #expression from 2612.14006, in hartree units
    def d2_Pmig_dp_dcostheta_lab_hartree(p, v, c_theta_lab):
        q = v #in hartree units, q = v since m_e = 1
        k = k_elec(p, v, c_theta_lab)
        phi = phi_migdal(k, q)
    
        num = (
             2**7
            *v**2
            *p**2
            *( (v - p*c_theta_lab)**2 + k**2*p**2*c_theta_lab**2)
            *np.exp(-2*phi/k)
        )
    
        den = (
             k**3
            *(1 - np.exp(-2*np.pi/k))
            *((v+k)**2 + 1)
            *((v-k)**2 + 1)
            *(1+p**2)**4
        )
    
        return num/den
    
    # compute in eV units
    def d2_Pmig_dp_dcostheta_lab_natural(p, v, c_theta_lab):
        p_hartree = p/mom_hartree 
        v_hartree = v/speed_hartree
    
        return d2_Pmig_dp_dcostheta_lab_hartree(p_hartree, v_hartree, c_theta_lab)
    
    
    def d2_Pmig_dEe_dcostheta_lab_natural(Ee, Enr, c_theta_lab):
        v = np.sqrt(2*Enr/m_hydrogen)
        p = np.sqrt(2*m_electron*Ee)
    
        p_hartree = p/mom_hartree 
        v_hartree = v/speed_hartree
    
    
        jac = (p_hartree*E_hartree)**(-1) #jacobian between d/dp and d/dEe
    
        return jac*d2_Pmig_dp_dcostheta_lab_hartree(p_hartree, v_hartree, c_theta_lab)
        
    def dP_dDeltaE(self, DeltaE, q_e):
        #DeltaE - electron kinetic + bound energy in eV
        #q_e - initial electron momentum in nuclear frame in eV
        v = q_e/self.m_electron
        Enr = 0.5*self.m_hydrogen*v**2
        Ee = DeltaE - self.hydrogen_energy
        
        cos_theta = np.linspace(-1.0, 1.0, 200)
        
        integrand = d2_Pmig_dEe_dcostheta_lab_natural(Ee, Enr, cos_theta)
        
        return integrate.trapezoid(integrand, cos_theta)

        
