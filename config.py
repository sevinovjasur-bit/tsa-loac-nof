"""Single source of all model, scenario and controller settings used in the paper."""

# ---------------------------------------------------------------- plant (Table 1)
PLANT = dict(
    N=25,                 # axial cells
    Ms=3500.0,            # sieve mass per bed, kg
    G_feed=2500.0e3 / 3600.0,   # feed gas, mol/s (2500 kmol/h)
    P_ads=6000.0,         # adsorption pressure, kPa
    T_feed=303.15,        # feed / ambient temperature, K
    y_feed_ppm=500.0,     # nominal feed water, ppmv
    qm=12.0,              # Langmuir capacity of the fresh sieve, mol/kg
    b303=100.0,           # Langmuir constant at 303.15 K, 1/kPa
    Qst=55.0e3,           # isosteric heat, J/mol
    ky=4.23,              # LDF coefficient (gas-phase mole fraction basis), mol/(kg s)
    cps=900.0,            # sieve heat capacity, J/(kg K)
    C_wall=7.0e6,         # lumped wall + inert balls, J/K
    P_reg=2000.0,         # regeneration pressure, kPa
    M_gas=0.0175,         # molar mass of regeneration gas, kg/mol
    cp_gas=2600.0,        # heat capacity of regeneration gas, J/(kg K)
    beta=3.0,             # heat-transfer units per cell
    dHd=50.0e3,           # heat of desorption, J/mol
    UA=600.0,             # heat loss coefficient of the bed, W/K
    T_heater_in=313.15,   # heater inlet temperature for duty calculation, K (40 degC)
    t_cool=3.0,           # cooling time, h
    t_switch=0.5,         # switching / standby margin, h
    dt_ads=60.0,          # integration step, adsorption, s
    dt_reg=30.0,          # integration step, heating, s
    y_floor_ppm=1.0e-3,   # analyser floor, ppmv
    spec_ppm=1.0,         # product specification, ppmv
    T_mark=393.15,        # outlet temperature that ends the desorption plateau, K (120 degC)
    t_mark_y4=2.5,        # time of the y4 feature after start of heating, h
)

# input ranges: t_ads [h], F_r [kg/s], T_r [degC], t_h [h]
U_MIN = [8.0, 0.4, 220.0, 3.0]
U_MAX = [24.0, 1.2, 290.0, 7.0]
U_NAMES = ["t_ads", "F_r", "T_r", "t_h"]
# output scaling: log10 ppmv, degC, h, degC
Y_SCALE = [1.0, 25.0, 0.5, 25.0]

# ---------------------------------------------------------------- scenario (Section 6.1)
SCEN = dict(
    n_cycles=240,
    n_ident=30,                  # open-loop identification cycles 0..29
    feed_steps=[(0, 500.0), (80, 620.0), (160, 540.0)],
    cap_loss_end=0.12,           # equilibrium capacity loss at cycle 240 (linear)
    mt_loss_end=0.25,            # mass-transfer coefficient loss at cycle 240 (linear)
    noise_sd=[0.05, 1.0, 0.03, 1.0],   # log10 ppmv, degC, h, degC
    n_warmup=40,                 # cycles at the test point before cycle 0
    n_runs=10,
    seed0=20261108,
)

U_TEST = [14.0, 0.70, 265.0, 5.0]
U_FIXED = [12.0, 0.80, 270.0, 5.0]
PRBS_AMP = 0.06
DITHER = 0.02

# ---------------------------------------------------------------- controllers (Sections 3.3, 4, 6.1)
CTRL = dict(
    lam=0.97,            # RLS forgetting factor
    P0=100.0,            # initial RLS covariance (identity multiple)
    trP_max=1.0e3,       # covariance trace limit
    lam_s=0.95,          # forgetting of the innovation-variance estimate
    Q=[1.0, 0.25, 0.25, 0.25],
    R=1.0e-6,
    eps0=1.0e-6,
    gamma=0.03,          # default only; evaluation uses the value selected in run_experiments.py
    eta=0.03,            # default only (selected by tuning)
    du_max=0.08,
    rho=1.0,             # default only (selected by tuning)
    w_energy=0.1,        # default only (selected by tuning)
    pi_kp=0.10,          # PI switching, per decade (normalized t_ads)
    pi_ki=0.05,
)

SWEEP_RUNS = 3           # evaluation seeds used in the Q-scale test

FIG_DPI = 600

