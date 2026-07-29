# Use GPR steered by a fitting config (note: Uses RooFit but functions are defined as python functions)
import ROOT
ROOT.EnableImplicitMT()
import os, sys, argparse, yaml
import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep
plt.style.use(hep.style.CMS)
plt.rcParams["figure.figsize"] = (12.5, 10.0)
cols = ['#4285f4','#ea4335','#fbbc05','#34a853', '#a00498', '#536267']
# Fitting
import scipy
from scipy.stats import chi2, norm
from scipy.optimize import minimize as ScipyMinimize
from iminuit import Minuit
from iminuit import minimize as MinuitMinimize
from iminuit.cost import LeastSquares 

# Package imports 
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import importlib

cwd = os.getcwd()

######### Stats ###############
def get_chi2(y, y_err, y_pred, y_pred_err, use_pred_err=False):
    """
    Calculate the chi2 value for the given data and model predictions.
    """
    # Filter out zeroes from the predictions
    zero_mask = (y == 0)
    y = y[~zero_mask]
    y_err = y_err[~zero_mask]
    y_pred = y_pred[~zero_mask]
    y_pred_err = y_pred_err[~zero_mask]
    # Calculate the chi2 value
    if use_pred_err:
        chi2 = np.sum(((y - y_pred) / np.sqrt(y_pred_err**2 + y_err**2))**2)
    else:
        chi2 = np.sum(((y - y_pred) / y_err)**2)
    return chi2

############# GPR likelihood definition ################
def GP_noise(params,X1, y1, X2, kernel_func, noise):
    """
    Calculate the posterior mean (non-parametric part) and covariance matrix for y2
    based on the corresponding input X2, the noisy observations 
    (y1, X1), and the prior kernel function.
    """
    jitter = 1e-8
    K11 = kernel_func(X1, X1,*params) + np.diag(noise**2 + jitter)
    K12 = kernel_func(X1, X2,*params)
    # Does K21 * (K11^-1) (solve does K11^-1 * K12)
    solved = scipy.linalg.solve(K11, K12, assume_a='pos').T    
    r = y1
    μ2 = solved @ r

    K22 = kernel_func(X2, X2,*params)
    K2 = K22 - (solved @ K12)
    return μ2, np.sqrt(np.diag(K2))

def gp_lml(params, x, y, noise, bkg_func, n_bkg_params, sig_func, n_sig_params, kernel_func):
    X = x[:, None]
    Y = y[:, None]
    y_prior_bkg = np.zeros_like(Y)
    y_prior_sig = np.zeros_like(Y)

    bkg_params = None
    signal_params = None

    if n_bkg_params > 0:
        bkg_params = params[:n_bkg_params]
        y_prior_bkg = bkg_func(X, *bkg_params)

    if n_sig_params > 0:
        signal_params = params[n_bkg_params:n_bkg_params+n_sig_params]
        y_prior_sig = sig_func(X.reshape(-1), *signal_params)[:, None]

    kernel_params = params[n_bkg_params+n_sig_params:-1]
    
    YFIT = Y - y_prior_bkg - params[-1]*y_prior_sig
    
    #K11 = kernel_func(X, X, *kernel_params) + np.diag(noise**2)
    #_, K11_logdet = np.linalg.slogdet(K11)
    #return 2.0*(0.5*(YFIT.T @ np.linalg.inv(K11) @ YFIT) + 0.5*K11_logdet + 0.5*np.float64(Y.shape[0])*np.log(2*np.pi))
    jitter = 1e-8
    K11 = kernel_func(X, X, *kernel_params) + np.diag(noise**2 + jitter)
    sign, K11_logdet = np.linalg.slogdet(K11)
    if sign <= 0:
        return np.inf
    alpha = scipy.linalg.solve(K11, YFIT, assume_a='pos')
    quad = (YFIT.T @ alpha).item()
    return (2.0 * (0.5 * quad + 0.5 * K11_logdet + 0.5 * Y.shape[0] * np.log(2*np.pi)))

############### Sampling #############
# Sample the GP
def sample_GP_noise(params, X1, y1, X2, kernel_func, noise, n_samples):
    jitter = 1e-8
    K11 = kernel_func(X1, X1,*params) + np.diag(noise**2 + jitter)
    K12 = kernel_func(X1, X2,*params)
    # Does K21 * (K11^-1) (solve does K11^-1 * K12)
    solved = scipy.linalg.solve(K11, K12, assume_a='pos').T    
    r = y1
    μ2 = solved @ r

    K22 = kernel_func(X2, X2,*params)
    K2 = K22 - (solved @ K12)

    # Symmetrise
    K2 = 0.5 * (K2 + K2.T)
    K2 = K2 + np.eye(K2.shape[0]) * 1e-10

    sample = np.random.multivariate_normal(mean=μ2.flatten(), cov=K2, size=n_samples)

    return sample

################### Code #################
parser = argparse.ArgumentParser()
parser.add_argument('--data_file', type=str, required=True, help="Input data file")
parser.add_argument('--signal_file', type=str, required=True, help="Input signal file (splines)")
parser.add_argument('--outdir', default='test')
parser.add_argument('--config', default="fit_config.yaml")
args = parser.parse_args()

plot_dir = f"plots/{args.outdir}"
os.makedirs(plot_dir, exist_ok=True)

config = None
with open(args.config, 'r') as config_stream:
    config = yaml.full_load(config_stream)

signal_mass = config["signal"]["mass"]
signal_lumiscale = (config["signal"]["lumi"] * config["signal"]["xs"])

f = ROOT.TFile(args.data_file)
h = f.Get(config["data"]["hist_name"])
h.Rebin(config["data"]["rebin"])

# Load data
x_edges = []
x = []
y = []
dy = []
for i in range(1,h.GetNbinsX()+1):
    if(h.GetBinContent(i)>-1):
        x_edges.append(h.GetBinLowEdge(i))
        x.append(h.GetBinCenter(i))
        y.append(h.GetBinContent(i))
        dy.append(h.GetBinErrorUp(i))
x_edges.append(h.GetBinLowEdge(h.GetNbinsX()+1))
x = np.array(x)
y = np.array(y)
dy = np.array(dy)
x_edges = np.array(x_edges)
x_widths = x_edges[1:] - x_edges[:-1]
dx = x_widths[0]

# Restrict to range
fit_range = config["fit_settings"]["range"]
fit_range_down = fit_range[0]
fit_range_up = fit_range[1]
if fit_range_down is None: fit_range_down = x_edges[0]
if fit_range_up is None: fit_range_up = x_edges[-1]
print(f"\nRestricting data to range [{fit_range_down}, {fit_range_up}]")
range_mask = (x >= fit_range_down) & (x < fit_range_up)
x = x[range_mask]
y = y[range_mask]
dy = dy[range_mask]
x_widths = x_widths[range_mask]
x_edges = np.concatenate([(x - (0.5*x_widths)), [x[-1] + (0.5*x_widths[-1])]])

########## Signal ###################
f_sig = ROOT.TFile(args.data_file)
spline = ROOT.TFile(f"{args.signal_file}", "READ")
spline_mean = spline.Get("spline_mean")
spline_alpha = spline.Get("spline_alpha")
spline_norm = spline.Get("spline_norm")
spline_n = spline.Get("spline_n")
spline_sigma = spline.Get("spline_sigma")
mean_val = spline_mean.Eval(signal_mass)
alpha_val = spline_alpha.Eval(signal_mass)
norm_val = spline_norm.Eval(signal_mass) * (signal_lumiscale / (1.0 * 1000.0)) * dx
n_val = spline_n.Eval(signal_mass)
sigma_val = spline_sigma.Eval(signal_mass)

# Plot the signal template
sig_func = None
sig_func_name = "CB_pdf"
params_sig = {
    "a": norm_val,
    "mu": mean_val,
    "sigma": sigma_val,
    "n": n_val,
    "alpha": alpha_val,
}
bounds_sig = {
    "a": [norm_val, norm_val],
    "mu": [mean_val, mean_val],
    "sigma": [sigma_val, sigma_val],
    "n": [n_val, n_val],
    "alpha": [alpha_val, alpha_val],
}
sig_func = getattr(importlib.import_module(f"functions.signal"), f"{sig_func_name}")
y_sig = sig_func(x, **params_sig)

if (config["signal"]["inject"] != 0):
    y = y + (config["signal"]["inject"]*y_sig)

fig, ax = plt.subplots()
ax.plot(x, y_sig, label="Signal spline", color="red")
ax.set_xlabel(r"$m_{jj}$ [GeV]")
ax.set_ylabel(f"Events/{dx} GeV")
ax.set_xlim(x_edges[0], x_edges[-1])
ax.set_ylim(0, None)
ax.legend()
hep.cms.label(data=False, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=ax)
plt.savefig(f"{plot_dir}/sig_spline.png")

########## Background ##################
bkg_func = None
bkg_func_name = config["fit_settings"]["background_function"]  

params_bkg = dict()
bounds_bkg = dict()
if bkg_func_name is not None:
    bkg_func = getattr(importlib.import_module(f"functions.background"), f"{bkg_func_name}")
    bkg_func_name_param = bkg_func_name.replace("_simpson", "")
    params_bkg = config["fit_settings"][bkg_func_name_param]["init"]
    bounds_bkg = config["fit_settings"][bkg_func_name_param]["bounds"]
    
    # Recalculate norm
    print(f"Starting with p0 of {params_bkg['p0']}")
    params_bkg["p0"] = 1.0
    norm_factor_start = 1/(np.trapezoid(bkg_func(x, **params_bkg), x=x))
    print(f"p0 is {norm_factor_start:.3e} for unit area for initial parameters, multiplying by integral {np.sum(y):.3e} to get p0 guess of {norm_factor_start*np.sum(y):.3e}")
    params_bkg["p0"] = norm_factor_start*np.sum(y)
    bounds_bkg["p0"] = [0.0, 10.0*params_bkg["p0"]]

    # Fit
    print("\nMinimizing bkg function")
    loss_bkg = LeastSquares(x, y, dy, bkg_func)
    m_bkg = Minuit(loss_bkg, **params_bkg)
    for param_bkg in params_bkg.keys():
        m_bkg.limits[param_bkg] = bounds_bkg[param_bkg]
    #m_bkg.simplex()
    m_bkg.migrad()
    m_bkg.hesse()
    print(m_bkg)
    for param_bkg in params_bkg.keys():
        params_bkg[param_bkg] = m_bkg.values[param_bkg]
    y_fit_bkg = bkg_func(x,**params_bkg)
    max_residual = np.max(np.abs(y - y_fit_bkg))
    print(f"The max residual is: {max_residual}")

    # Covariance sampling
    print("\nSampling from covariance matrix")
    param_names = list(m_bkg.parameters)
    mu = np.array([m_bkg.values[name] for name in param_names])
    cov = np.array([[m_bkg.covariance[i, j] for j in param_names] for i in param_names])
    n_samples = 1000
    rng = np.random.default_rng(42)
    lower = np.array([bounds_bkg[n][0] if bounds_bkg[n][0] is not None else -np.inf for n in param_names])
    upper = np.array([bounds_bkg[n][1] if bounds_bkg[n][1] is not None else  np.inf for n in param_names])
    accepted = []
    while len(accepted) < n_samples:
        trial = rng.multivariate_normal(mu, cov, size=n_samples)
        mask = np.all((trial >= lower) & (trial <= upper), axis=1)
        accepted.extend(trial[mask])
    samples = np.array(accepted[:n_samples])

    y_bkg_samples = np.empty((n_samples, len(x)))
    for i in range(n_samples):
        pars = {name: samples[i, j] for j, name in enumerate(param_names)}
        y_bkg_samples[i] = bkg_func(x, **pars)

    y_bkg_mean = np.mean(y_bkg_samples, axis=0)
    y_bkg_lo = np.percentile(y_bkg_samples, 16, axis=0)
    y_bkg_hi = np.percentile(y_bkg_samples, 84, axis=0)

    # Plot
    fig, axs = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.1), sharex=True)
    hep.histplot(y, bins=x_edges, yerr=dy, ax=axs[0], label=f"Data", histtype='errorbar', color='black', density=False)
    axs[0].plot(x, y_fit_bkg, label=f"{bkg_func_name} postfit", color="blue")
    axs[0].fill_between(x, y_bkg_lo, y_bkg_hi, alpha=0.5, color='blue', label='68% CL from sampling')
    axs[0].set_xlabel("")
    axs[0].set_ylabel(f"Events/{dx} GeV")
    axs[0].set_xlim(x_edges[0], x_edges[-1])
    axs[0].set_yscale('log')
    axs[0].legend()
    # Plot the pulls
    bar_widths = x_edges[1:] - x_edges[:-1]#
    pulls_num = (y - y_fit_bkg)
    pulls_den = dy
    pulls = pulls_num / pulls_den
    axs[1].bar(x, pulls, width=bar_widths, color='blue', alpha=0.5, label='Pulls')
    axs[1].set_xlabel(r"$m_{jj}$ [GeV]")
    axs[1].set_ylabel("Pulls")
    axs[1].axhline(0, color='black', linestyle='--')
    axs[1].set_ylim(-5, 5)
    hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=axs[0])
    plt.savefig(f"{plot_dir}/param_only_fit.png")

    # Plot residual
    fig, ax = plt.subplots()
    hep.histplot(y - y_fit_bkg, bins=x_edges, yerr=dy, ax=ax, label=f"Data", histtype='errorbar', color='black', density=False)
    ax.fill_between(x, y_bkg_lo - y_fit_bkg, y_bkg_hi - y_fit_bkg, alpha=0.5, color='blue', label='68% CL from sampling')
    ax.set_xlabel(r"$m_{jj}$ [GeV]")
    ax.set_ylabel(f"Residuals/{dx} GeV")
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.axhline(0, color='black', linestyle='--')
    ax.legend()
    hep.cms.label(data=False, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=ax)
    plt.savefig(f"{plot_dir}/param_only_fit_residuals.png")

############### GPR ########################
kernel_func = None
kernel_func_name = config["kernel_settings"]["kernel"]
kernel_func = getattr(importlib.import_module(f"functions.kernel"), f"{kernel_func_name}")
params_kernel = config["kernel_settings"][kernel_func_name]["init"]
bounds_kernel = config["kernel_settings"][kernel_func_name]["bounds"]

# All params together in a list
if bkg_func_name is not None:
    params = [params_bkg[param_name] for param_name in params_bkg.keys()] + [params_sig[param_name] for param_name in params_sig.keys()] + [params_kernel[param_name] for param_name in params_kernel.keys()] + [1]
    bounds = [bounds_bkg[bound_name] for bound_name in bounds_bkg.keys()] + [bounds_sig[bound_name] for bound_name in bounds_sig.keys()] + [bounds_kernel[bound_name] for bound_name in bounds_kernel.keys()] + [[-20, 20]]
    # Positive signal strength restriction
    #bounds = [bounds_bkg[bound_name] for bound_name in bounds_bkg.keys()] + [bounds_sig[bound_name] for bound_name in bounds_sig.keys()] + [bounds_kernel[bound_name] for bound_name in bounds_kernel.keys()] + [[0, 20]]
else:
    params = [params_sig[param_name] for param_name in params_sig.keys()] + [params_kernel[param_name] for param_name in params_kernel.keys()] + [1]
    bounds = [bounds_sig[bound_name] for bound_name in bounds_sig.keys()] + [bounds_kernel[bound_name] for bound_name in bounds_kernel.keys()] + [[-20, 20]]
    # Positive signal strength restriction
    #bounds = [bounds_sig[bound_name] for bound_name in bounds_sig.keys()] + [bounds_kernel[bound_name] for bound_name in bounds_kernel.keys()] + [[0, 20]]

print("\nFitting GPR with")
print(f"Params: {params}")
print(f"Bounds: {bounds}")

# Use minuit explicitly
def gp_cost(*pars):
    return gp_lml(
        np.array(pars),
        x, y, dy,
        bkg_func, len(params_bkg.keys()),
        sig_func, len(params_sig.keys()),
        kernel_func
    )
m_gp = Minuit(gp_cost, *params)
for i, (lo, hi) in enumerate(bounds):
    m_gp.limits[i] = (lo, hi)
m_gp.simplex()
m_gp.migrad()
m_gp.hesse()

fit_params = np.array([m_gp.values[i] for i in range(len(params))])
fit_params_minuit = m_gp
fit_params_err = m_gp.errors

print("GPR Minuit result: \n", m_gp)
print(f"\nFitted strength: {fit_params[-1]:.2f} +/- {fit_params_err[-1]:.3f}")

## Plot result
bkg_func_params = []
if bkg_func_name is not None:
    bkg_func_params = fit_params[:len(params_bkg)]
sig_func_params = fit_params[len(params_bkg):len(params_bkg) + len(params_sig)]
kernel_params = fit_params[len(params_bkg) + len(params_sig):-1]

# Get GPR predictions
y_fit_bkg = np.zeros_like(y)
if bkg_func_name is not None:
    y_fit_bkg = bkg_func(x, *bkg_func_params)
y_fit_sig = sig_func(x, *sig_func_params) * fit_params[-1]
yp, yp_err = GP_noise(kernel_params, x[:, None], y - y_fit_bkg - y_fit_sig, x[:, None], kernel_func, dy)
yp_bkg = yp + y_fit_bkg
yp_tot = yp_bkg + y_fit_sig

chi2 = get_chi2(y, dy, yp_tot, yp_err, use_pred_err=True)
ndf = len(y) - len(fit_params)

## Plot GPR performance at fitting the residuals
y_residual = y - y_fit_bkg
fig, axs = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.1), sharex=True)
hep.histplot(y_residual, bins=x_edges, yerr=dy, ax=axs[0], label=f"Data", histtype='errorbar', color='black', density=False)
axs[0].plot(x, yp, label="GPR fit (bkg,sig subtracted)", color='blue', zorder=10)
axs[0].plot(x, y_fit_sig, label=f"Signal (r={fit_params[-1]:.2f}+/-{fit_params_err[-1]:.3f})", color='red')
axs[0].fill_between(x, yp-yp_err, yp+yp_err, alpha=0.5, color='blue')
axs[0].text(0.55, 0.85, f"$\chi^{2}/ndf$: {chi2:.2f}/{ndf} = {chi2/ndf:.2f}", fontsize=16, transform=axs[0].transAxes)
axs[0].set_xlabel("")
axs[0].set_ylabel(f"Data - Param")
axs[0].set_xlim(x_edges[0], x_edges[-1])
axs[0].legend()
# Pulls
bar_widths = x_edges[1:] - x_edges[:-1]
pulls_num = (y_residual - yp - y_fit_sig)
pulls_den = np.sqrt(yp_err**2 + dy**2)
pulls_prefit = y_residual/dy
pulls = pulls_num / pulls_den
axs[1].bar(x, pulls_prefit, width=bar_widths, color='red', alpha=0.5, label='Pulls (param func only)')
axs[1].bar(x, pulls, width=bar_widths, color='blue', alpha=0.5, label='Pulls (full fit)')
axs[1].axhline(0, color='black', linestyle='--')
axs[1].set_xlabel(r"$m_{jj}$ [GeV]")
axs[1].set_ylabel("Pulls")
axs[1].set_ylim(-5, 5)
axs[1].legend(fontsize=16)
hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=axs[0])
plt.savefig(f"{plot_dir}/postfit_residual_pulls.png")

# Plot postfit (pulls)
# Set ylim min based on signal size
max_mag_sig = np.max(np.abs(y_fit_sig))
fig, axs = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.1), sharex=True)
hep.histplot(y, bins=x_edges, yerr=dy, ax=axs[0], label=f"Data", histtype='errorbar', color='black', density=False)
axs[0].plot(x, yp_bkg, label="Background prediction", color='blue', zorder=10)
axs[0].plot(x, y_fit_sig, label=f"Signal (r={fit_params[-1]:.2f}+/-{fit_params_err[-1]:.3f})", color='red')
axs[0].fill_between(x, yp_bkg-yp_err, yp_bkg+yp_err, alpha=0.5, color='blue')
axs[0].text(0.55, 0.65, f"$\chi^{2}/ndf$: {chi2:.2f}/{ndf} = {chi2/ndf:.2f}", fontsize=16, transform=axs[0].transAxes)
axs[0].set_xlabel("")
axs[0].set_ylabel(f"Events/{dx} GeV")
axs[0].set_xlim(x_edges[0], x_edges[-1])
axs[0].set_ylim(0.1*max_mag_sig, None)
axs[0].set_yscale('log')
axs[0].legend()
# Pulls
bar_widths = x_edges[1:] - x_edges[:-1]
pulls_num = (y - yp_tot)
pulls_den = np.sqrt(yp_err**2 + dy**2)
pulls = pulls_num / pulls_den
# Pulls with only param function
pulls_param = (y - y_fit_bkg)/dy
axs[1].bar(x, pulls_param, width=bar_widths, color='red', alpha=0.5, label='Pulls (bkg func only)')
axs[1].bar(x, pulls, width=bar_widths, color='blue', alpha=0.5, label='Pulls')
axs[1].axhline(0, color='black', linestyle='--')
axs[1].set_xlabel(r"$m_{jj}$ [GeV]")
axs[1].set_ylabel("Pulls")
axs[1].set_ylim(-5, 5)
axs[1].legend(fontsize=16)
hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=axs[0])
plt.savefig(f"{plot_dir}/postfit_pulls.png")

# Plot postfit (Residuals with signal overlaid)
fig, axs = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.1), sharex=True)
hep.histplot(y, bins=x_edges, yerr=dy, ax=axs[0], label=f"Data", histtype='errorbar', color='black', density=False)
axs[0].plot(x, yp_bkg, label="Background prediction", color='blue', zorder=10)
axs[0].plot(x, y_fit_sig, label=f"Signal (r={fit_params[-1]:.2f}+/-{fit_params_err[-1]:.3f})", color='red')
axs[0].fill_between(x, yp_bkg-yp_err, yp_bkg+yp_err, alpha=0.5, color='blue')
axs[0].text(0.55, 0.65, f"$\chi^{2}/ndf$: {chi2:.2f}/{ndf} = {chi2/ndf:.2f}", fontsize=16, transform=axs[0].transAxes)
axs[0].set_xlabel("")
axs[0].set_ylabel(f"Events/{dx} GeV")
axs[0].set_xlim(x_edges[0], x_edges[-1])
axs[0].set_ylim(0.1*max_mag_sig, None)
axs[0].set_yscale('log')
axs[0].legend()
# Pulls
bar_widths = x_edges[1:] - x_edges[:-1]
resid = y - yp_bkg
axs[1].axhline(0, color='black', linestyle='--', lw=1)
hep.histplot(resid, bins=x_edges, yerr=np.sqrt(dy**2 + yp_err**2), ax=axs[1], histtype='errorbar', color='black', density=False)
hep.histplot(y_fit_sig, bins=x_edges, ax=axs[1], label=f"Signal (r={fit_params[-1]:.2f}+/-{fit_params_err[-1]:.3f})", histtype='step', color='red', density=False)
axs[1].set_xlabel(r"$m_{jj}$ [GeV]")
axs[1].set_ylabel("Residuals")
axs[1].set_ylim(-3*max_mag_sig, 3*max_mag_sig)
hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=axs[0])
plt.savefig(f"{plot_dir}/postfit_residual.png")

# Plot the GPR uncertainty as a function of the prediction
fig, axs = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.1), sharex=True)
hep.histplot(y, bins=x_edges, yerr=dy, ax=axs[0], label=f"Data", histtype='errorbar', color='black', density=False)
axs[0].plot(x, yp_tot, label="S+B prediction", color='blue', zorder=10)
axs[0].fill_between(x, yp_tot-yp_err, yp_tot+yp_err, alpha=0.5, color='blue')
axs[0].set_xlabel("")
axs[0].set_ylabel(f"Events/{dx} GeV")
axs[0].set_xlim(x_edges[0], x_edges[-1])
axs[0].set_yscale('log')
axs[0].legend()
# Ratio 
err_ratio = yp_err/yp_tot
axs[1].stairs(err_ratio, edges=x_edges, baseline=0, color="red")
axs[1].stairs(-err_ratio, edges=x_edges, baseline=0, color="blue")
axs[1].errorbar(x, (y - yp_tot)/yp_tot, yerr=dy/yp_tot, color="black", fmt="o")
axs[1].axhline(0, color='black', linestyle='--')
axs[1].set_xlabel(r"$m_{jj}$ [GeV]")
axs[1].set_ylabel("(Data - Pred)/Pred")
hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=axs[0])
plt.savefig(f"{plot_dir}/postfit_ratio.png")

# Plot the absolute value of the relative err
fig, ax = plt.subplots()
ax.plot(x, err_ratio, color="red", label="Residual GPR err")
ax.plot(x, dy/y, color="black", label="Data err")
ax.set_xlabel("Mjj")
ax.set_ylabel("Fir err/pred")
ax.set_yscale("log")
ax.legend()
hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=ax)
plt.savefig(f"{plot_dir}/postfit_uncert.png")


# Covariance sampling from postfit
param_names = list(fit_params_minuit.parameters)
mu = np.array([fit_params_minuit.values[name] for name in param_names])
cov = np.array([[fit_params_minuit.covariance[i, j] for j in param_names] for i in param_names])
n_samples = 1000
rng = np.random.default_rng(42)
#samples = rng.multivariate_normal(mean=mu, cov=cov, size=n_samples)
# Reject out-of-bounds samples
lower = np.array([bounds[n][0] if bounds[n][0] is not None else -np.inf for n in range(len(param_names))])
upper = np.array([bounds[n][1] if bounds[n][1] is not None else  np.inf for n in range(len(param_names))])
accepted = []
while len(accepted) < n_samples:
    trial = rng.multivariate_normal(mu, cov, size=n_samples)
    mask = np.all((trial >= lower) & (trial <= upper), axis=1)
    accepted.extend(trial[mask])
samples = np.array(accepted[:n_samples])

samples_bkg_params = samples[:, :len(params_bkg)]
samples_sig_params = samples[:, len(params_bkg):len(params_bkg) + len(params_sig)]
samples_kernel_params = samples[:, len(params_bkg) + len(params_sig):-1]
samples_signal_strength = samples[:, -1]

y_fit_bkg_samples = np.empty((n_samples, len(x)))
y_fit_sig_samples = np.empty((n_samples, len(x)))
y_fit_gpr_resid_samples = np.empty((n_samples, len(x)))
y_fit_gpr_samples = np.empty((n_samples, len(x)))
y_fit_samples = np.empty((n_samples, len(x)))
for i in range(n_samples):
    y_fit_bkg_samples[i] = bkg_func(x, *samples_bkg_params[i, :])
    y_fit_sig_samples[i] = sig_func(x, *samples_sig_params[i, :]) * samples_signal_strength[i]
    gpr_draw = sample_GP_noise(samples_kernel_params[i, :],
        x[:, None],
        y - y_fit_bkg_samples[i] - y_fit_sig_samples[i],
        x[:, None],
        kernel_func,
        dy,
        n_samples=1,
    )[0]
    y_fit_gpr_resid_samples[i] = gpr_draw
    y_fit_gpr_samples[i] = y_fit_bkg_samples[i] + y_fit_gpr_resid_samples[i]
    y_fit_samples[i] = y_fit_gpr_samples[i] + y_fit_sig_samples[i]

y_fit_mean = np.mean(y_fit_samples, axis=0)
y_fit_lo = np.percentile(y_fit_samples, 16, axis=0)
y_fit_hi = np.percentile(y_fit_samples, 84, axis=0)

# Plot the prediction mean and 68% CL from sampling
fig, axs = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.1), sharex=True)
hep.histplot(y, bins=x_edges, yerr=dy, ax=axs[0], label=f"Data", histtype='errorbar', color='black', density=False)
axs[0].plot(x, y_fit_mean, label="S+B prediction (mean sample)", color='blue', zorder=10)
axs[0].fill_between(x, y_fit_lo, y_fit_hi, alpha=0.5, color='blue')
axs[0].set_xlabel("")
axs[0].set_ylabel(f"Events/{dx} GeV")
axs[0].set_xlim(x_edges[0], x_edges[-1])
axs[0].set_yscale('log')
axs[0].legend()
# Ratio 
axs[1].stairs((y_fit_hi - y_fit_mean)/y_fit_mean, edges=x_edges, baseline=0, color="red")
axs[1].stairs((y_fit_lo - y_fit_mean)/y_fit_mean, edges=x_edges, baseline=0, color="blue")
axs[1].errorbar(x, (y - y_fit_mean)/y_fit_mean, yerr=dy/y_fit_mean, color="black", fmt="o")
axs[1].axhline(0, color='black', linestyle='--')
axs[1].set_xlabel(r"$m_{jj}$ [GeV]")
axs[1].set_ylabel("(Data - Pred)/Pred")
hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=axs[0])
plt.savefig(f"{plot_dir}/postfit_ratio_sample.png")

# Plot the absolute value of the relative err
fig, ax = plt.subplots()
ax.plot(x, (y_fit_mean - y_fit_lo)/y_fit_mean, color="red", label="S+B 68% CL")
ax.plot(x, dy/y, color="black", label="Data err")
ax.set_xlabel("Mjj")
ax.set_ylabel("Fit err/pred")
ax.set_yscale("log")
ax.legend()
hep.cms.label(data=True, llabel="Private Work", rlabel=r"Level-1 Scouting", ax=ax)
plt.savefig(f"{plot_dir}/postfit_uncert_sample.png")
