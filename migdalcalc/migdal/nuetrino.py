#quench.py - define nuclear quenching models
import numpy as np
import scipy.interpolate as interp
import scipy.special as special
import pandas as pd

import os

def dSig_dEnr_cevns(E_nr, E_nu, N, Z):
    """
    Calculate the double differential CEnVS cross section in cm^2/eV
    """
    #rescale inputs to GeV
    E_nr_GeV = 1e-9*E_nr
    E_nu_GeV = 1e-9*E_nu
    
    #1/keV^2 -> 1/eV^2
    conv = (1e-3)
    
    return dSig_dEnr_cevns_GeV(E_nr_GeV, E_nu_GeV, N, Z)*conv

def dSig_dEnr_cevns_GeV(E_nr, E_nu, N, Z):
    A = N + Z
    sin2_thetaW=0.23120
    GF=1.664*1e-5
    Q=N-(1-4*sin2_thetaW)*Z
    m_A = A*0.93 #in GeV
    factor = 1/((5.06*1e13)**2)  #TODO: what is this factor, probably conversion to cm^2/gram or something
    
    diff_dCENs = factor*((GF**2)*(Q**2)*m_A/(4*np.pi))*(1-((m_A*E_nr)/(2*E_nu**2)))*FSquared(A,E_nr)
  
    ## return in cm²/keV^2, but input in GeV, #why is it only 1e-6 and not 1e-12?
    return diff_dCENs*1e-6
        
def FSquared(A, E_R):
    """
    Calculate the form factor given an recoil energy and atomic mass number using the Helm parameterisation. 
    
    Input: 
    - E_R   Recoil Energy in GeV
    - A:    Atomic mass number 
    
    Output: 
    - Form Factor
    """
    m = 0.9315*A  # GeV  
    s = 0.9       # fm
    a = 0.52      # fm
    c = 1.23*A**(1/3) - 0.60  # fm
    R1 = np.sqrt(c**2 + 7/3 * np.pi**2 *a**2  - 5*s**2)  # fm
   
    # Transform to natural units
    R1_NU = R1/0.1975       # GeV^-1
    s_NU = s/0.1975         # GeV^-1
    q = np.sqrt(2*m*E_R)    # GeV
    
    j_n = special.spherical_jn(1,q*R1_NU)
    
    return(3*j_n/(q*R1_NU))**2 * np.exp(-q**2 *s_NU**2)

nu_flux_data = pd.read_csv("input/Total_nu_flux.csv", header=None)
nu_flux_data.columns = ["energy", "flux"]

nu_flux_E = np.array(nu_flux_data.energy)*1e6 #convert energies in table to eV
nu_flux = np.array(nu_flux_data.flux)*1e-6 #convert fluxes from [cm^2/s MeV^-1] to [cm^2/s eV^-1]

nu_flux_interp = interp.interp1d(nu_flux_E, nu_flux, fill_value='extrapolate')
