####################### Correa et al. (2015c) concentration #############
#
# Semi-analytic concentration-mass-redshift model of Correa, Wyithe,
# Schaye & Duffy (2015, MNRAS 452, 1217; arXiv:1502.00391), "The
# accretion history of dark matter haloes III: a physical model for the
# concentration-mass relation". Used here in its INTENDED form (the
# "Option A" of the Ludlow/Correa comparison): c depends only on the
# halo's mass M(z_i), its redshift z_i and the cosmology. The merger
# tree enters only through the host mass at each snapshot -- the host's
# earlier history is replaced by the analytic EPS-mean MAH. Every host
# of a given mass at a given snapshot therefore gets the same c, i.e.
# this is a no-assembly-bias reference model for the host concentration.
#
# Model (C15 eqs. numbered as in the paper):
#
#   MAH of a halo of mass M(z_i) at z_i (eq.2, from Correa+15a, Paper I):
#
#       M(z) = M(z_i) (1+z-z_i)^a~ exp[b~ (z-z_i)]               z > z_i
#
#       a~ = [1.686 sqrt(2/pi) dD/dz|_zi / D(z_i)^2 + 1] f(M_i)   (eq.3)
#       b~ = -f(M_i)                                              (eq.4)
#       f  = [sigma^2(M_i/q) - sigma^2(M_i)]^(-1/2)               (eq.5)
#       q  = 4.137 z_f^-0.9476                                    (eq.7)
#       z_f = -0.0064 (lgM_i)^2 + 0.0237 lgM_i + 1.8837           (eq.8)
#
#   with sigma(M) the z=0 linear rms (top hat; SatGen's co.sigma, i.e.
#   the same Eisenstein & Hu transfer function COMMAH uses), D(z) the
#   exact growth factor normalised to 1 at z=0 (see
#   growth_and_derivative for why not co.D), and masses in Msun (no h). As in Correa's own
#   COMMAH code (calc_ab), z_f/q are evaluated at M_i = M(z_i), not M0.
#   The eq.7-8 coefficients were set for WMAP5 and are used unchanged
#   for every cosmology (as COMMAH does).
#
#   Formation redshift z_-2: the MAH reaches the mass now inside r_-2,
#       M(z_-2) = M_i Y(1)/Y(c),  Y(u) = ln(1+u) - u/(1+u)       (eq.10-11)
#   so that (eq.18):
#       Y(1)/Y(c) = (1+z_-2-z_i)^a~ exp[b~ (z_-2-z_i)]
#
#   Inner density tracks the critical density at z_-2 (eq.15-16):
#       <rho>(<r_-2) = A rhoc(z_-2)
#       c^3 Y(1)/Y(c) = (A/200) [Om(1+z_-2)^3+OL]/[Om(1+z_i)^3+OL]
#
#   Eq.16 gives z_-2(c) in closed form (COMMAH formationz), so eq.18
#   becomes a 1D root-find in c (COMMAH _minimize_c, brentq).
#
# Mass definition: C15 use M200c and c200c = r200c/r_-2. SatGen trees use
# Bryan & Norman Mvir (cfg.Dvsample, wrt rhoc). cvir_Correa15 converts
# self-consistently: M200c is obtained from Mvir with the NFW profile
# implied by the Correa c200c itself (fixed-point), and the returned
# concentration is c_vir = Rvir/r_-2, as SubEvo's NFW(Mvir,c,Delta_BN)
# host needs.
#
# Calibration constant A (C15 sec.4.2 and App.B; COMMAH getAscaling):
#   WMAP1 853, WMAP3 850, WMAP5 887, WMAP7 887, WMAP9 950,
#   Planck13 880, Planck15 880.
# The BolshoiP cosmology (h=0.678, Om=0.307, s8=0.823, ns=0.96) is
# essentially Planck13 (h=0.671, Om=0.317, s8=0.823, ns=0.962), so
# A = 880 is the default here.
#
# Caveat (C15 sec.7): calibrated on RELAXED OWLS DMONLY haloes (centre
# offset < 0.07 Rvir); no high-mass/high-z upturn; NFW assumed.
#
# Validated against COMMAH v0.3's own unit tests (see _selftest below).
#
#########################################################################

import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

import config as cfg
import cosmo as co

#########################################################################

#---calibration constants (C15 App.B / COMMAH getAscaling)

A_C15 = {'wmap1': 853., 'wmap3': 850., 'wmap5': 887., 'wmap7': 887.,
    'wmap9': 950., 'planck13': 880., 'planck15': 880.}
A_DEFAULT = A_C15['planck13'] # BolshoiP ~ Planck13

Y1 = np.log(2.) - 0.5

#---auxiliary functions

def Y(u):
    """
    NFW mass function Y(u) = ln(1+u) - u/(1+u)   (C15 eq.11)
    """
    return np.log(1.+u) - u/(1.+u)

def _growth_integral(z,Om,OL):
    return quad(lambda x: (1.+x)/(Om*(1.+x)**3+OL)**1.5, z, np.inf)[0]

def growth_and_derivative(z,Om,OL):
    """
    Exact linear growth factor D(z) of a flat LCDM universe (Heath 1977
    integral, normalised to 1 at z=0) and its analytic derivative dD/dz
    -- the same expressions as COMMAH's growthfactor/_deriv_growth.

    Why not SatGen's co.D: that is the Carroll, Press & Turner (1992)
    approximation, which is fine for D itself (<0.5%) but its slope is
    off by ~4% at z=0 (dD/dz = -0.450 vs exact -0.471 for WMAP5), and
    a~ (eq.3) depends directly on dD/dz, biasing low-z c by ~1-2%.

    Syntax:

        growth_and_derivative(z,Om,OL)

    Return:

        D, dD/dz (floats; dD/dz < 0)
    """
    E = np.sqrt(Om*(1.+z)**3 + OL)
    I = _growth_integral(z,Om,OL)
    I0 = _growth_integral(0.,Om,OL)
    D = E*I/I0
    dDdz = (1.5*Om*(1.+z)**2*I/E - (1.+z)/E**2) / I0
    return D,dDdz

def alpha_beta_tilde(Mi,zi,cosmo=None):
    """
    MAH indices of a halo of mass Mi [Msun] at redshift zi, C15 eqs.3-8
    (COMMAH calc_ab).

    Syntax:

        alpha_beta_tilde(Mi,zi,cosmo=None)

    where

        Mi: halo mass M200c at zi [Msun] (float)
        zi: redshift (float)
        cosmo: SatGen-style cosmology dict (default cfg.cosmo)

    Return:

        a~, b~ (floats)
    """
    if cosmo is None: cosmo = cfg.cosmo
    lgM = np.log10(Mi)
    zf = -0.0064*lgM**2 + 0.0237*lgM + 1.8837               # eq.8
    q = 4.137 * zf**(-0.9476)                               # eq.7
    sig = co.sigma(Mi,z=0.,**cosmo)
    sigq = co.sigma(Mi/q,z=0.,**cosmo)
    f = (sigq**2 - sig**2)**(-0.5)                          # eq.5
    D,dDdz = growth_and_derivative(zi,cosmo['omega_M_0'],
        cosmo['omega_lambda_0'])
    a = (1.686*np.sqrt(2./np.pi)*dDdz/D**2 + 1.) * f        # eq.3
    b = -f                                                  # eq.4
    return a,b

def z_m2_of_c(c,zi,A,Om,OL):
    """
    Formation redshift z_-2 implied by a concentration c (c200c) at zi,
    from C15 eq.16 solved for z_-2 (COMMAH formationz). Clipped below at
    zi (a z_-2 < zi would mean r_-2 is less dense than A rhoc(zi)).
    """
    rho_m2 = 200. * c**3 * Y1/Y(c)       # <rho>(<r_-2)/rhoc(zi)
    x = ((1.+zi)**3 + OL/Om) * rho_m2/A - OL/Om
    return max(np.cbrt(x) - 1., zi)

def _residual(c,zi,a,b,A,Om,OL):
    """ C15 eq.18: Y(1)/Y(c) - (1+z_-2-zi)^a~ exp[b~(z_-2-zi)] """
    zm2 = z_m2_of_c(c,zi,A,Om,OL)
    return Y1/Y(c) - (1.+zm2-zi)**a * np.exp(b*(zm2-zi))

#---main solver, in Correa's own variables

def c200c_Correa15(M200c,z,A=A_DEFAULT,cosmo=None,c_lo=1.01,c_hi=1000.):
    """
    Correa+15 concentration of a halo of mass M200c [Msun] at redshift z.

    Syntax:

        c200c_Correa15(M200c,z,A=880.,cosmo=None,c_lo=1.01,c_hi=1000.)

    where

        M200c: halo mass [Msun] (float)
        z: redshift (float)
        A: <rho>(<r_-2) = A rhoc(z_-2) calibration (default 880, Planck)
        cosmo: SatGen-style cosmology dict (default cfg.cosmo)
        c_lo, c_hi: root bracket. c=1 is always a trivial root (r_-2 =
            r200, z_-2 = z), so c_lo must sit just above 1; the residual
            is negative there and positive at large c.

    Return:

        c200c, z_-2 (floats; NaN, NaN if the root is not bracketed)
    """
    if cosmo is None: cosmo = cfg.cosmo
    Om,OL = cosmo['omega_M_0'],cosmo['omega_lambda_0']
    a,b = alpha_beta_tilde(M200c,z,cosmo)
    args = (z,a,b,A,Om,OL)
    if _residual(c_lo,*args) * _residual(c_hi,*args) > 0.:
        warnings.warn("c200c_Correa15: root not bracketed for "
            "lgM=%.3f, z=%.3f"%(np.log10(M200c),z))
        return np.nan,np.nan
    c = brentq(_residual,c_lo,c_hi,args=args,xtol=1e-6)
    return c, z_m2_of_c(c,z,A,Om,OL)

#---mass-definition conversion (pure NFW algebra, fixed r_-2)

def convert_c(c1,Delta1,Delta2):
    """
    Concentration of an NFW halo under a different overdensity
    definition, both wrt the critical density at the same redshift.
    Solves Delta1 c1^3 Y(x)/(Y(c1) x^3) = Delta2 for x = c2.
    """
    if Delta1 == Delta2: return c1
    g = lambda x: Delta1*c1**3*Y(x)/(Y(c1)*x**3) - Delta2
    return brentq(g,1e-3*c1,1e3*c1,xtol=1e-8)

def cvir_Correa15(Mvir,z,Dvir,A=A_DEFAULT,cosmo=None,tol=1e-6,
    maxiter=30):
    """
    Correa+15 concentration for a SatGen (Bryan & Norman) virial mass.

    Self-consistent fixed point: M200c -> c200c (C15) -> cvir (same
    r_-2) -> M200c = Mvir Y(c200c)/Y(cvir) -> ...

    Syntax:

        cvir_Correa15(Mvir,z,Dvir,A=880.,cosmo=None)

    where

        Mvir: virial mass [Msun] (float)
        z: redshift (float)
        Dvir: virial overdensity wrt rhoc(z), e.g. cfg.Dvsample[iz]

    Return:

        cvir, c200c, M200c, z_-2 (floats; NaNs on failure)
    """
    M200 = Mvir
    for i in range(maxiter):
        c200,zm2 = c200c_Correa15(M200,z,A,cosmo)
        if not np.isfinite(c200):
            return np.nan,np.nan,np.nan,np.nan
        cv = convert_c(c200,200.,Dvir)
        M200_new = Mvir * Y(c200)/Y(cv)
        if abs(np.log(M200_new/M200)) < tol:
            M200 = M200_new
            break
        M200 = M200_new
    else:
        warnings.warn("cvir_Correa15: Mvir->M200c did not converge")
    c200,zm2 = c200c_Correa15(M200,z,A,cosmo)
    cv = convert_c(c200,200.,Dvir)
    return cv,c200,M200,zm2

#########################################################################
#
# Tabulation on a tree's snapshot grid. Since c depends only on (M,z),
# the c_vir(lgMvir, snapshot) table is built once (per cosmology/A) and
# interpolated in lgMvir for every tree, instead of solving for each of
# the ~1517 x 359 host snapshots.
#
#########################################################################

class Correa15Table(object):
    """
    Tabulated Correa+15 c_vir(lgMvir) at each snapshot of the tree grid.

    Syntax:

        tab = Correa15Table(lgM_grid=np.arange(6.,15.01,0.05),
            zsample=cfg.zsample,Dvsample=cfg.Dvsample,A=880.,cosmo=None)
        tab.save(fname) / Correa15Table.load(fname)
        cvir = tab(Mvir,iz)

    Attributes:

        .lgM: lgMvir grid (1d)
        .z, .Dv: snapshot redshifts / overdensities (1d)
        .cvir, .c200c, .zm2: tables, shape (Nz, NlgM)
        .A: calibration constant used
    """
    def __init__(self,lgM_grid=None,zsample=None,Dvsample=None,
        A=A_DEFAULT,cosmo=None,verbose=False,_empty=False):
        if _empty: return
        self.lgM = np.arange(6.,15.01,0.05) if lgM_grid is None \
            else np.asarray(lgM_grid)
        self.z = cfg.zsample if zsample is None else np.asarray(zsample)
        self.Dv = cfg.Dvsample if Dvsample is None else \
            np.asarray(Dvsample)
        self.A = A
        Nz,NM = len(self.z),len(self.lgM)
        self.cvir = np.full((Nz,NM),np.nan)
        self.c200c = np.full((Nz,NM),np.nan)
        self.zm2 = np.full((Nz,NM),np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for iz in range(Nz):
                for j in range(NM):
                    cv,c2,M2,zm = cvir_Correa15(10.**self.lgM[j],
                        self.z[iz],self.Dv[iz],A,cosmo)
                    self.cvir[iz,j],self.c200c[iz,j],self.zm2[iz,j] = \
                        cv,c2,zm
                if verbose and (iz % 50 == 0 or iz == Nz-1):
                    print("Correa15Table: snapshot %d/%d (z=%.2f)"%
                        (iz+1,Nz,self.z[iz]),flush=True)

    def __call__(self,Mvir,iz):
        """ c_vir at snapshot index iz, linear in lgMvir; NaN outside
        the grid or where the table is NaN """
        lgM = np.log10(Mvir)
        row = self.cvir[iz]
        if np.isscalar(lgM):
            if lgM < self.lgM[0] or lgM > self.lgM[-1]: return np.nan
        out = np.interp(lgM,self.lgM,row,left=np.nan,right=np.nan)
        return out

    def save(self,fname):
        np.savez(fname,lgM=self.lgM,z=self.z,Dv=self.Dv,A=self.A,
            cvir=self.cvir,c200c=self.c200c,zm2=self.zm2)

    @classmethod
    def load(cls,fname):
        d = np.load(fname)
        tab = cls(_empty=True)
        for k in ('lgM','z','Dv','cvir','c200c','zm2'):
            setattr(tab,k,d[k])
        tab.A = float(d['A'])
        return tab

#---per-tree host history, mirroring ludlow.concentration_history_Ludlow2016

def concentration_history_Correa15(mass,redshift,Delta,c_guess,
    table=None,A=A_DEFAULT):
    """
    Correa+15 concentration of the host (id=0) at every snapshot of a
    SatGen tree, from the host's mass at that snapshot only.

    Syntax:

        concentration_history_Correa15(mass,redshift,Delta,c_guess,
            table=None,A=880.)

    where

        mass: (Nbranch,Nz) tree mass array (only mass[0] is used)
        redshift: snapshot redshifts (redshift[0]=z0, increasing)
        Delta: virial overdensity per snapshot, e.g. cfg.Dvsample
        c_guess: the tree's Zhao host concentration[0,:]; snapshots with
            c_guess<=0 (SatGen -99 dummy) are skipped and returned -99,
            exactly as in the Ludlow version
        table: a Correa15Table built on the same snapshot grid (strongly
            recommended for many trees); if None, solve directly
        A: calibration constant (used only when table is None)

    Return:

        c: host c_vir per snapshot (-99 where skipped; c_guess where the
            solve failed)
        z_2: z_-2 per snapshot (NaN where skipped or failed; only
            available when solving directly or from the table's zm2)
        ok: boolean per snapshot
    """
    Mh = mass[0]
    Nz = len(Mh)
    c = np.full(Nz,-99.)
    z_2 = np.full(Nz,np.nan)
    ok = np.zeros(Nz,dtype=bool)
    if table is not None and not np.allclose(table.z[:Nz],redshift[:Nz]):
        raise ValueError("Correa15Table snapshot grid does not match "
            "the tree's redshift grid")
    for iz in range(Nz):
        if not (c_guess[iz] > 0. and Mh[iz] > 0.):
            continue
        if table is not None:
            ci = table(Mh[iz],iz)
            zi = np.interp(np.log10(Mh[iz]),table.lgM,table.zm2[iz])
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ci,_,_,zi = cvir_Correa15(Mh[iz],redshift[iz],Delta[iz],A)
        if np.isfinite(ci):
            c[iz],z_2[iz],ok[iz] = ci,zi,True
        else:
            c[iz] = c_guess[iz]
    return c,z_2,ok

#########################################################################
#
# "Option B": C15's density relation applied halo by halo, with z_-2
# read off the halo's OWN main-progenitor history instead of the
# analytic EPS-mean MAH of eq.2.
#
# This is how A was calibrated in the first place: Correa+15b (Paper II,
# arXiv:1501.04382, Sec.3.3) fit NFW profiles to individual relaxed
# haloes, took z_-2 from each halo's own main-progenitor mass history,
# and least-squares fit <rho>(<r_-2) = A rhoc(z_-2) over the individual
# haloes (A = 900 +/- 50, relaxed, WMAP5). It is also the Ludlow+14
# construction (main-progenitor MAH, z_-2 where M_main = M_-2), and is
# the same equation as SatGen's ludlow.py except that the host's main
# branch replaces the collapsed mass history.
#
# Mass definitions: C15/C15b use M200c histories. The tree's main
# branch is Bryan & Norman Mvir; with convert_200c=True each snapshot's
# Mvir is converted to M200c with the host's own (Zhao) c at that
# snapshot -- the profile SatGen actually assigns it -- before z_-2 is
# located. M_-2 is a physical mass, so it is the same in either
# definition.
#
#########################################################################

def _z_of_history(Mtarget,Mhist,zhist):
    """
    First redshift (going back in time) at which a monotonized mass
    history falls to Mtarget, linear in log M vs log(1+z). Returns
    zhist[0] if Mtarget >= Mhist[0], and NaN if the history never gets
    that low (target below the resolved branch).
    """
    Mm = np.minimum.accumulate(Mhist)
    if Mtarget >= Mm[0]: return zhist[0]
    if Mtarget < Mm[-1]: return np.nan
    j = np.argmax(Mm < Mtarget)         # first snapshot below target
    lm0,lm1 = np.log(Mm[j-1]),np.log(Mm[j])
    lz0,lz1 = np.log1p(zhist[j-1]),np.log1p(zhist[j])
    if lm1 == lm0: return zhist[j]
    return np.expm1(lz0 + (np.log(Mtarget)-lm0)*(lz1-lz0)/(lm1-lm0))

def cvir_Correa15_MAH(Mhist,zhist,Dvhist,chist=None,A=A_DEFAULT,
    cosmo=None,convert_200c=True,c_lo=1.01,c_hi=200.):
    """
    Option-B Correa+15 concentration of a halo identified at zhist[0],
    from its own main-progenitor history.

    Solves for c200c:
        200 c^3 Y(1)/Y(c) = A E^2(z_-2)/E^2(z_i)               (C15 eq.16)
    with z_-2 the redshift at which the main branch (in M200c if
    convert_200c) first falls to M_-2 = Mvir_i Y(1)/Y(c_vir(c)).

    Syntax:

        cvir_Correa15_MAH(Mhist,zhist,Dvhist,chist=None,A=880.,
            cosmo=None,convert_200c=True)

    where

        Mhist: main-branch Mvir [Msun] from the identification snapshot
            backwards, Mhist[0] = Mvir(z_i) (1d array); entries <=0 or
            NaN (SatGen -99 / h5 NaN) end the usable history
        zhist: matching redshifts, increasing (1d array)
        Dvhist: matching virial overdensities wrt rhoc, e.g. Dvsample
        chist: matching host c_vir used to convert Mvir -> M200c (the
            tree's host concentration row); required if convert_200c
        A: <rho>(<r_-2) = A rhoc(z_-2) normalization

    Return:

        cvir, c200c, z_-2 (floats; NaNs if the root is not bracketed)
    """
    if cosmo is None: cosmo = cfg.cosmo
    Om,OL = cosmo['omega_M_0'],cosmo['omega_lambda_0']
    Mhist = np.asarray(Mhist,dtype=float)
    zhist = np.asarray(zhist,dtype=float)
    ok = Mhist > 0.
    if convert_200c:
        ok &= np.asarray(chist) > 0.
    nok = len(ok) if ok.all() else int(np.argmin(ok)) # first invalid
    Mhist,zhist = Mhist[:nok],zhist[:nok]
    # M_-2/Mvir >= Y(1)/Y(c_hi) (~4.5% for c_hi=200), so the history
    # below 1% of Mvir_i is never needed -- keep one point past that
    below = np.where(Mhist < 0.01*Mhist[0])[0]
    if below.size:
        Mhist,zhist = Mhist[:below[0]+1],zhist[:below[0]+1]
    n = len(Mhist)
    if convert_200c:
        cv = np.asarray(chist,dtype=float)[:n]
        c2 = np.array([convert_c(cv[k],Dvhist[k],200.) for k in range(n)])
        Mh = Mhist * Y(c2)/Y(cv)
    else:
        Mh = Mhist
    zi,Dvi,Mvi = zhist[0],Dvhist[0],Mhist[0]
    E2i = Om*(1.+zi)**3 + OL

    def zm2(c200):
        cvir = convert_c(c200,200.,Dvi)
        return _z_of_history(Mvi*Y1/Y(cvir),Mh,zhist)

    def resid(c200):
        z2 = zm2(c200)
        if not np.isfinite(z2): z2 = zhist[-1]
        return 200.*c200**3*Y1/Y(c200) - A*(Om*(1.+z2)**3+OL)/E2i

    if resid(c_lo)*resid(c_hi) > 0.:
        return np.nan,np.nan,np.nan
    c200 = brentq(resid,c_lo,c_hi,xtol=1e-6)
    return convert_c(c200,200.,Dvi), c200, zm2(c200)

def concentration_history_Correa15_tree(mass,redshift,Delta,c_guess,
    A=A_DEFAULT,convert_200c=True,cosmo=None):
    """
    Option-B Correa+15 concentration of the host (id=0) at every snapshot
    of a SatGen tree, each from the host's own main branch at and before
    that snapshot. Same interface and conventions as
    ludlow.concentration_history_Ludlow2016, so it drops into the same
    evolve pipeline.

    Syntax:

        concentration_history_Correa15_tree(mass,redshift,Delta,c_guess,
            A=880.,convert_200c=True)

    where

        mass: (Nbranch,Nz) tree mass array (only mass[0] is used)
        redshift: snapshot redshifts, increasing (redshift[0]=z0)
        Delta: virial overdensity per snapshot, e.g. cfg.Dvsample
        c_guess: the tree's Zhao host concentration[0,:]. Snapshots with
            c_guess<=0 (SatGen -99 dummy) are skipped and returned -99.
            Also used to convert the main branch Mvir -> M200c.
        A: <rho>(<r_-2) = A rhoc(z_-2) normalization

    Return:

        c: host c_vir per snapshot (-99 where skipped; c_guess where the
            solve failed, e.g. M_-2 below the resolved main branch)
        z_2: z_-2 per snapshot (NaN where skipped or failed)
        ok: boolean per snapshot (False where skipped or failed)
    """
    Mh = mass[0]
    Nz = len(Mh)
    c = np.full(Nz,-99.)
    z_2 = np.full(Nz,np.nan)
    ok = np.zeros(Nz,dtype=bool)
    for iz in range(Nz):
        if not (c_guess[iz] > 0. and Mh[iz] > 0.):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ci,_,zi = cvir_Correa15_MAH(Mh[iz:],redshift[iz:],
                    Delta[iz:],c_guess[iz:],A=A,cosmo=cosmo,
                    convert_200c=convert_200c)
            except ValueError:
                ci,zi = np.nan,np.nan
        if np.isfinite(ci):
            c[iz],z_2[iz],ok[iz] = ci,zi,True
        else:
            c[iz] = c_guess[iz]
    return c,z_2,ok

#########################################################################
#
# Self-test against COMMAH v0.3 (commah/tests/test_commah.py): c200c of
# a 1e12 Msun halo, using COMMAH's own WMAP5 ("WMAP5_mean") and Planck13
# parameter sets (flat, N_nu=0). COMMAH uses cosmolopy's EH transfer
# function; co.sigma uses SatGen's port of it, so close (not bit-exact)
# agreement is expected.
#
#########################################################################

def _cosmo_dict(h,Om,Ob,ns,s8):
    d = {'omega_M_0':Om,'omega_lambda_0':1.-Om,'omega_b_0':Ob,'h':h,
        'n':ns,'sigma_8':s8,'N_nu':0,'omega_n_0':0.,'omega_k_0':0.,
        'baryonic_effects':False,'MassVarianceChoice':0}
    d['k0'] = co.k0(**d)
    return d

def _selftest():
    wmap5 = _cosmo_dict(0.719,0.258,0.044,0.963,0.796)
    planck13 = _cosmo_dict(0.671,0.317,0.050,0.9624,0.82344)
    tests = [ # (label, cosmo, A, z, COMMAH c200c for M200c=1e12 at z)
        ('WMAP5 z=0', wmap5, 887., 0., 7.66308),
        ('Planck13 z=0', planck13, 880., 0., 9.250262507139139),
        ('WMAP5 z=2', wmap5, 887., 2., 4.26342),
        ]
    print("%-14s %10s %10s %8s"%("case","this","COMMAH","diff"))
    for lab,cos,A,z,cref in tests:
        c,zm2 = c200c_Correa15(1e12,z,A,cos) # M=1e12 at z (=zi)
        print("%-14s %10.4f %10.4f %7.2f%%"%(lab,c,cref,100*(c/cref-1)))
    # COMMAH test_evolution: halo with 1e12 at z=0 traced back along its
    # own MAH to z=1,2, then c(M(z),z)
    a,b = alpha_beta_tilde(1e12,0.,wmap5)
    for z,cref in ((1.,5.70009),(2.,4.55295)):
        Mz = 1e12*(1.+z)**a*np.exp(b*z)
        c,_ = c200c_Correa15(Mz,z,887.,wmap5)
        print("%-14s %10.4f %10.4f %7.2f%%"%("WMAP5 evo z=%g"%z,c,cref,
            100*(c/cref-1)))

if __name__ == "__main__":
    _selftest()
