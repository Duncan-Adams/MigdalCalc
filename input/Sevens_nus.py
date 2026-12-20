#!/usr/bin/env python
# coding: utf-8

# In[ ]:


### Migdal neutrinos XENON1T
from matplotlib import pyplot as plt
import numpy as np
import math
import scipy.interpolate as spi
from scipy import special, integrate
import pandas as pd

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




def d_CENs(E_R, E_nu, N, Z):
    
    sin2_thetaW=0.23120
    GF=1.664*1e-5
    Q=N-(1-4*sin2_thetaW)*Z
    m_A = 132*0.93
    
    factor = 1/((5.06*1e13)**2)
    
    
    diff_dCENs = factor*((GF**2)*(Q**2)*m_A/(4*math.pi))*(1-((m_A*E_R)/(2*E_nu**2)))*FSquared(132,E_R)
    
    
    ## return in cm²/keV^2, but input in GeV
    return diff_dCENs*1e-6

import pandas as pd
import numpy as np
import scipy.interpolate as spi

total_nu_flux = pd.read_csv("Total_nu_flux.csv", header=None)
total_nu_flux.columns = ["migdal1", "migdal2"]
total_nu_flux_E = list(total_nu_flux.migdal1) ##MeV
total_nu_flux = list(total_nu_flux.migdal2) ##cm^-2*s^-1*MeV**-1
total_nu_flux_MeV = spi.interpolate.interp1d(total_nu_flux_E, total_nu_flux, fill_value='extrapolate')

