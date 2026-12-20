import numpy as np
from . import kinematics as kin

import scipy.integrate as integrate
from scipy.special import erf
from scipy.special import spherical_jn
from scipy.interpolate import interp1d as interp1d


# ~ vesc = 533.0
# ~ sigmav = 156.0
# ~ ve = 232.0
# ~ v0 = np.sqrt(2)*sigmav

ve = 220
vesc = 544

v0 = 220.0
sigmav = v0/np.sqrt(2)

def sigma_N(sigma_n, A, m_dm):
    m_n = 0.931*1e9
    m_T = A*m_n
    
    mu_n = kin.mu(m_n, m_dm)
    mu_T = kin.mu(m_T, m_dm)
    
    r = mu_T/mu_n

    return (A**2)*(r**2)*sigma_n
    
# ~ def dm_maxwell_dist(v):

    # ~ # Nesc - normalisation constant
    # ~ Nesc = (erf(vesc/(np.sqrt(2.0)*sigmav)) - np.sqrt(2.0/np.pi)*(vesc/sigmav)*np.exp(-vesc**2/(2.0*sigmav**2)))

    # ~ aplus = np.minimum((v+ve), vesc)/(np.sqrt(2)*sigmav)
    # ~ aminus = np.minimum((v-ve), vesc)/(np.sqrt(2)*sigmav)
    
    # ~ f = np.exp(-aminus**2) - np.exp(-aplus**2)

    # ~ return v*f/(np.sqrt(2*np.pi)*sigmav*ve*Nesc)
    
#standard halo model integrated over angles
def f_shm_marginalized(v):
    Nesc = (erf(vesc/(np.sqrt(2.0)*sigmav)) - np.sqrt(2.0/np.pi)*(vesc/sigmav)*np.exp(-vesc**2/(2.0*sigmav**2)))
    
    dist = (
        2*np.exp(-(v**2 + ve**2)/v0**2)*np.sinh(2*v*ve/v0**2)
    +   (np.exp(-(v+ve)**2/v0**2) - np.exp(-vesc**2/v0**2))*np.heaviside(np.abs(v + ve) - vesc, 1)
    -   (np.exp(-(v-ve)**2/v0**2) - np.exp(-vesc**2/v0**2))*np.heaviside(np.abs(v - ve) - vesc, 1)
    )
    
    pref = (1/(Nesc))*(v/(np.sqrt(np.pi)*v0*ve))
    return pref*dist
    
    # ~ return v*f/(np.sqrt(2*np.pi)*sigmav*ve*Nesc)

def vmin(E_R, deltaE, m_dm, A):
    m_n = 0.931*1e9
    m_T = A*m_n
    mu = kin.mu(m_T, m_dm)
    return 3e5*(m_T*E_R + mu*deltaE)/(mu*np.sqrt(2*m_T*E_R)) #km/s
    
vmin_range = np.concatenate((np.linspace(0, 1, 10), np.geomspace(1, 1000, 1000))) # should probably save and load this to a file but w/e
eta_arr = np.zeros(len(vmin_range))
for (i, vm) in enumerate(vmin_range):
    eta = integrate.quad(lambda v: f_shm_marginalized(v)/v, vm, vesc + ve, limit=100)[0]
    if np.abs(eta < 1e-10):
        eta = 0.0
    eta_arr[i] = max(eta, 0)
    
eta_dm = interp1d(vmin_range, eta_arr, bounds_error=False, fill_value=0)

def helm_factor_SI(q_eV, A):
    #equations from lewin and smith
    
    a = 0.52 #fm
    s = 0.9 #fm
    c = 1.23*A**(1/3) - 0.6 #fm
    
    r_n = np.sqrt(c**2 + (7/3)*np.pi**2*a**2 - 5*s**2)
    
    q_MeV = 1e-6*q_eV   
    
    hbarc = 197 #MeV fm
    
    qr = q_MeV*r_n/(hbarc)
    qs = q_MeV*s/hbarc
    
    res = np.where(qr > 1e-6,
        3*np.exp(-0.5*(qs)**2)*(np.sin(qr) - qr*np.cos(qr))/(qr)**3,
        1.0
    )

    return res

def dR0_dEnr(rho_dm, m_dm, sigma_n, A):
    m_n = 0.931*1e9
    m_T = A*m_n

    v0 = 220 #km/s
    v_esc = 544 #km/s
    c = 3e5 #km/s
    
    mu_T = kin.mu(m_T, m_dm)
    sigma = sigma_N(sigma_n, A, m_dm)
    
    # mu_T_keV = 1e-3*mu_T
    # mu_T_kg = (1.782*1e-36)*mu_T
    # km_to_cm = 1e5
    # inv_seconds_to_inv_days = 60*60*24
    # prefactor = (1/2)*(rho_dm/m_dm)*(1/mu_T_keV)*(1/mu_T_kg)*km_to_cm*inv_seconds_to_inv_days

    inv_seconds_to_inv_days = 60*60*24

    r = 4*(m_dm*m_T)/(m_dm+m_T)**2
    E0 = 0.5*m_dm*(v0/c)**2 #in eV

    atoms_per_kg = (6.02e26/A)
    dm_per_inv_cm_cubed = (rho_dm/m_dm)
    km_to_cm = 1e5

    prefactor = (2/np.sqrt(np.pi))*atoms_per_kg*dm_per_inv_cm_cubed*v0*km_to_cm*inv_seconds_to_inv_days #atoms/kg cm^2/day
    #cross section in cm^2/atom leaves us with 1/seconds

    
    # ~ def dR(E_nr):
        # ~ vm = vmin(E_nr, 0.0, m_dm, A)
        # ~ R0 = prefactor*sigma*(helm_factor_SI(np.sqrt(2*m_T*E_nr), A))**2
        # ~ dR0dEr = (R0/(E0*r))*np.exp(-E_nr/(E0*r))

        # ~ k_esc_over_k_0 =  (erf(v_esc/v0) - np.sqrt(4/np.pi)*(v_esc/v0)*np.exp(-v_esc**2/(v0**2)))
        # ~ k_0_over_k_esc = 1/k_esc_over_k_0

        # ~ # return dR0dEr
        # ~ return (R0/(E0*r))*eta_dm(vm)
        # ~ return (k_0_over_k_esc)*(dR0dEr - (R0/(E0*r))*np.exp(-v_esc**2/v0**2))
        
    def dR(E_nr):
        vm = vmin(E_nr, 0.0, m_dm, A)
        F = np.abs(helm_factor_SI(np.sqrt(2*m_T*E_nr), A))
        ev_to_kg = 1.782e-36
        return 0.5*(1/kin.mu(m_dm, m_n)**2)*(1/ev_to_kg)*A**2*sigma_n*F**2*(0.3*1e9/m_dm)*eta_dm(vm)*(3e5*3e10)*inv_seconds_to_inv_days

        
    return dR

