import yaml
import os

import numpy as np
import scipy.integrate as integrate
from scipy.interpolate import interp1d, CubicSpline


from .migdal import migdal 
from .migdal import nuclear
from .migdal import kinematics as kin
from .migdal import nuetrino
from .migdal import dm

class migdalcalc():
    def __init__(self, target='Xe-131', nuclear_data_name='endfBVIII'):
        target_directory = os.path.dirname(__file__) + '/../targets/'
        yaml_file = target_directory + target + '.yaml'
        data = None
        
        with open(yaml_file, 'r') as yf:
            data = yaml.safe_load(yf)
            
        self.A = data['A']
        self.Z = data['Z']
        self.N = self.A - self. Z
        self.abundance = data['abundance']
            
        migdal_methods_dict = dict()
        
        for method in data['methods']:
            method_name = list(method.keys())[0]
            method_type = method[method_name][0]
            match method_type:
                case 'dipole':
                    #method[1] for dipole 
                    datafile_path = method[method_name][1]
                    mig_meth = migdal.migdal_dipole(datafile_path, target_directory)
                    
                case 'cox':
                    element = method[method_name][1]
                    mig_meth = migdal.migdal_pcmigdal(element, self.A)
                    
                case 'hydrogen-analytic':
                    mig_meth = migdal.migdal_hydrogen()
                    
                case _:
                    print(f"{name} is not a valid migdal method")
                    mig_meth = None
                    
            migdal_methods_dict = migdal_methods_dict | {method_name: mig_meth}
            
        self.migdal_methods_dict = migdal_methods_dict
                
        nuclear_dict = dict()
        for ds in data['nuclear_datasets']:
            nuclear_dict = nuclear_dict | ds
            
        nuclear_dataset = nuclear_dict[nuclear_data_name]
        
        if 'use_endf_format' in data.keys():
            if data['use_endf_format'] is True:
                self.nuc = nuclear.nuclear_endf(self.A, target_directory + nuclear_dataset[0])
        
        else:
            self.nuc = nuclear.nuclear(self.A, target_directory + nuclear_dataset[0],  target_directory + nuclear_dataset[1])
            
    def dPmig_dDeltaE(self, DeltaE, q_e, name=None):
        if name is None:
            name = list(self.migdal_methods_dict.keys())[0]
        return self.migdal_methods_dict[name].dP_dDeltaE(DeltaE, q_e)
        
        
    #differential migdal rate in Enr and DeltaE
    def d2R_dEnr_dDeltaE(self, En, method='ibe'):
        A = self.A
        
        E0 = kin.E0(A, En)
        elastic_spectrum = self.nuc.dSig_dEnr(En)
        
        def migdal_spectrum(Enr, DeltaE):
            q_e = kin.q_e(Enr, A)
            return elastic_spectrum(Enr)*self.dPmig_dDeltaE(DeltaE, q_e, method)
            
        return migdal_spectrum
    
    #differential migdal rate in cos theta and DeltaE
    def d2R_dc_dDeltaE_lab(self, En, method='ibe'):
        A = self.A
        E0 = kin.E0(A, En)
        
        spectrum_Enr = self.d2R_dEnr_dDeltaE(En, method)
        #jacobian of Enr -> cos theta_n_lab
        J = lambda dE, c: kin.Jac_lab(dE, c, A, En) 
        
        def migdal_spectrum(deltaE, c):
            return spectrum_Enr(kin.E_Recoil(deltaE, c, A, En), deltaE)*J(deltaE, c)
            
        return migdal_spectrum

    #differential rate in cos theta_CM and Delta E, based on eqn 94 of ibe
    def d2R_dc_dDeltaE_CM(self, En, method='ibe'):
        A = self.A
        E0 = kin.E0(A, En)
        
        spectrum_Enr = self.d2R_dEnr_dDeltaE(En, method)
        #jacobian of Enr -> cos theta_n_CM
        J = lambda dE, c: kin.Jac_CM_ibe(dE, c, A, En) 
        
        def migdal_spectrum(deltaE, c):
            return spectrum_Enr(kin.E_Recoil_CM(deltaE, c, A, En), deltaE)*J(deltaE, c)
            
        return migdal_spectrum
    
    # Helper function that converts Eion to deltaE for a given quenching model Y(Enr)
    def _get_DeltaE_Eion(self, c, En, Y):
        A = self.A
        E0 = kin.E0(A, En)
        
        dE_max = kin.DeltaE_Max(A, En, c)
        dE_range = np.geomspace(1e-3, dE_max, 1000)
        
        Eion_arr = []
        
        for dE in dE_range:
            ER = kin.E_Recoil(dE, c, A, En)
            Eion = Y(ER)*ER + dE
            Eion_arr.append(Eion)
        
        return interp1d(Eion_arr, dE_range, bounds_error=False, fill_value = 0)
    
    #differential migdal rate in ionization energy at fixed (Lab) angle
    def dR_dEion(self, c, En, Y, method='ibe'):
        dE_c_spec = self.d2R_dc_dDeltaE(En, method)
        DeltaE_Eion = self._get_DeltaE_Eion(c, En, Y)
        
        def Eion_spectrum(Eion):
            return dE_c_spec(DeltaE_Eion(Eion), c)
            
        return Eion_spectrum

    #differential migdal rate in ionization energy at fixed (CM) angle, based on equation 94 of ibe
    def dR_dEion_CM_ibe(self, c, En, Y, method='ibe'):
        dE_c_spec = self.d2R_dc_dDeltaE_CM_ibe(En, method)
        DeltaE_Eion = self._get_DeltaE_Eion(c, En, Y)
        
        def Eion_spectrum(Eion):
            return dE_c_spec(DeltaE_Eion(Eion), c)
            
        return Eion_spectrum
        
    #Get the differenial migdal cross section, integrated over nuclear recoil energies, assuming Hard Sphere scattering
    # this might be broken after my extensive code updates
    def dR_dDeltaE_HS(self, En, method='ibe', flux=1):
        A = self.A
        m_e = 511000
        one_eV = 1
        m_n = 0.939*1e9
        M_A = A*m_n
        
        sigma = self.nuc.SIG(En)
        
        pref = 2*((m_e/one_eV)**2)*((1/(A+1))**2)
        
        dE_max = (A/(A+1))*En
        
        def migdal_spectrum_HS(dE):
            return flux*pref*En*(sigma/m_n)*self.mig.dP_dDeltaE(dE, method)*(2 - ((A+1)/A)*(dE/En))*np.sqrt(np.heaviside(dE_max - dE, 1)*(1 - ((A+1)/A)*(dE/En)))
        
        return migdal_spectrum_HS

    # this might be broken after my extensive code updates
    def dR_dEnr_HS_elastic(self, En, flux=1):
        A = self.A
        sigma = self.nuc.SIG(En)
        E0 = kin.E0(A, En)
        
        def elastic_spectrun_HS(E_nr):
            return np.heaviside(4*E0 - E_nr,1)*flux*sigma/(4*E0)
            
        return elastic_spectrun_HS
        
    # this might be broken after my extensive code updates
    def d2R_dEnr_dDeltaE_cevns(self, Enu, method='ibe'):
        A = self.A
        elastic_spectrum = nuetrino.dSig_dEnr_cevns
        
        def migdal_spectrum(Enr, DeltaE):
            return kin.q_e2(Enr, A)*elastic_spectrum(Enr, Enu, self.N, self.Z)*self.mig.dP_dDeltaE(DeltaE, method)
        
        return migdal_spectrum
        
    # this might be broken after my extensive code updates
    def d2R_dEnr_dDeltaE_WIMP(self, m_dm, sigma_n, rho_dm = 0.3*1e9, method='ibe'):
        A = self.A
        m_n = 0.939*1e9
        m_T = A*m_n
        ev_to_kg = 1.782e-36
        inv_seconds_to_inv_days = 60*60*24
        
        def migdal_spectrum(Enr, DeltaE):
            vm = dm.vmin(Enr, DeltaE, m_dm, A)
            F = np.abs(dm.helm_factor_SI(np.sqrt(2*m_T*Enr), A))
            dR0_dEnr_dv = 0.5*(1/kin.mu(m_dm, m_n)**2)*(1/ev_to_kg)*A**2*sigma_n*F**2*(rho_dm/m_dm)*dm.eta_dm(vm)*(3e5*3e10)*inv_seconds_to_inv_days
            
            return kin.q_e2(Enr, A)*dR0_dEnr_dv*self.mig.dP_dDeltaE(DeltaE, method)
        
        return migdal_spectrum

    # this might be broken after my extensive code updates
    def d2R_dEnr_dEion_cevns(self, Enu, Y, method='ibe'):
        A = self.A
        elastic_spectrum = nuetrino.dSig_dEnr_cevns
        
        def migdal_spectrum(Enr, Eion):
            DeltaE = Eion - Y(Enr)*Enr
            return kin.q_e2(Enr, A)*elastic_spectrum(Enr, Enu, self.N, self.Z)*self.mig.dP_dDeltaE(DeltaE, method)
            
        return migdal_spectrum
