# Signal GPR fit
import ROOT
import scipy.linalg
ROOT.EnableImplicitMT()
import os, sys, glob, pickle, argparse, subprocess, multiprocessing, itertools
# import jax
# import jax.numpy as jnp
import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt
from iminuit import Minuit
from iminuit import minimize as MinuitMinimize
from scipy.optimize import minimize as ScipyMinimize
from functools import partial
from scipy.stats import chi2, norm
import random
import mplhep as hep
plt.style.use(hep.style.CMS)
plt.rcParams["figure.figsize"] = (12.5, 10)

# Stats
def get_chi2_twosided(y, y_err, y_pred, y_pred_err, use_pred_err=False):
    """
    Calculate the chi2 value for the given data and model predictions.
    """
    # Upper and lower errors
    y_pred_err_down = y_pred_err[0]
    y_pred_err_up = y_pred_err[1]
    # Filter out zeroes from the predictions
    zero_mask = (y == 0)
    y = y[~zero_mask]
    y_err = y_err[~zero_mask]
    y_pred = y_pred[~zero_mask]
    y_pred_err_up = y_pred_err_up[~zero_mask]
    y_pred_err_down = y_pred_err_down[~zero_mask]
    # Calculate the chi2 value
    if use_pred_err:
        chi2_num = (y - y_pred)
        chi2_den = np.where(chi2_num > 0, np.sqrt(y_pred_err_up**2 + y_err**2), np.sqrt(y_pred_err_down**2 + y_err**2))
        chi2 = np.sum((chi2_num / chi2_den)**2)
    else:
        chi2 = np.sum(((y - y_pred) / y_err)**2)
    return chi2

# One dim error
def get_chi2(y, y_err, y_pred, y_pred_err, use_pred_err=False):
    """
    Calculate the chi2 value for the given data and model predictions.
    """
    # Filter out zeroes from the predictions
    zero_mask = (y == 0)
    y = y[~zero_mask]
    y_err = y_err[~zero_mask]
    y_pred = y_pred[~zero_mask]
    y_pred_err= y_pred_err[~zero_mask]
    # Calculate the chi2 value
    if use_pred_err:
        chi2 = np.sum(((y - y_pred) / np.sqrt(y_pred_err**2 + y_err**2))**2)
    else:
        chi2 = np.sum(((y - y_pred) / y_err)**2)
    return chi2

######################### Kernels #################################
# RBF
def exponentiated_quadratic(xa, xb, variance, scale):
    """Exponentiated quadratic  with K=1"""
    # L2 distance (Squared Euclidian)
    sq_norm = -0.5 * scipy.spatial.distance.cdist(xa, xb, 'sqeuclidean')/scale**2
    return variance*np.exp(sq_norm)

# Stationary Signal 
def stationary_signal(xa, xb, a, length_scale, signal_mass, signal_width):
    # RBF term
    sq_norm = -0.5 * scipy.spatial.distance.cdist(xa, xb, 'sqeuclidean')/length_scale**2
    K_rbf = np.exp(sq_norm)

    # Envelope term
    xa_env = (xa - signal_mass)**2
    xb_env = (xb - signal_mass)**2
    xa_env_i = xa_env[:, None, :]
    xb_env_j = xb_env[None, :, :]
    env_sum = -0.5 * (xa_env_i + xb_env_j)/signal_width**2
    K_env = (np.exp(env_sum)).sum(axis=2)

    K = K_rbf * K_env
    return a * K

# Signal + bkg kernel
def signal_plus_bkg(xa, xb, var0, l0, a, l1, m, t):
    K_bkg = exponentiated_quadratic(xa, xb, var0, l0)
    K_sig = stationary_signal(xa, xb, a, l1, m, t)
    K = K_bkg + K_sig
    #K = np.log(np.exp(K_bkg + 1e-10) + np.exp(K_sig + 1e-10) + 1e-10)
    #K = np.log(np.exp(K_bkg) + np.pow(1 + (K_sig/K_bkg), K_bkg))
    return K

############# GPR ################
def GP_noise(params, X1, y1, X2, kernel_func, noise):
    """
    Calculate the posterior mean and covariance matrix for y2
    based on the corresponding input X2, the noisy observations 
    (y1, X1), and the prior kernel function.

    Used for inference once the kernel hyperparameters are determined
    """
    exp_params = params 
    # If the params are in log space
    #exp_params = [np.exp(param) for param in params]
    K11 = kernel_func(X1, X1, *exp_params) + np.diag(noise) 
    K12 = kernel_func(X1, X2, *exp_params)
    solved = scipy.linalg.solve(K11, K12, assume_a='pos').T
    μ2 = solved @ y1
    K22 = kernel_func(X2, X2, *exp_params)
    K2 = K22 - (solved @ K12)
    return μ2, np.sqrt(np.diag(K2))

# Define the likelihood function
def gp_lml(params, x, y, noise, kernel_func):
    """
    Components:
    * X,y: From input histogram
    * K11: Kernel created from x values of the bins
        Hyperparameters:
        - length_scale: Horizontal scale
        - variance: Vertical scale
    * Noise: Noise term for each bin (usually sqrt(N))
    * kernel_func: Kernel function (like RBF)
    """
    X = x[:, None]
    Y = y[:, None]
    #exp_params = [np.exp(param) for param in params]
    exp_params = params
    K11 = kernel_func(X, X, *exp_params) + np.diag(noise)
    # Using logdet
    _, K11_logdet = np.linalg.slogdet(K11)
    return (y.T @ np.linalg.inv(K11) @ y) + 0.5*K11_logdet + 0.5*np.float64(y.shape[0])*np.log(2*np.pi)
    # Using regular det
    #return (y.T @ np.linalg.inv(K11) @ y) + 0.5*np.log(np.linalg.det(K11)) + 0.5*np.float64(y.shape[0])*np.log(2*np.pi)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    # Inputs 
    parser.add_argument("--input_file",default='resolved2016_reg2.root')
    parser.add_argument("--hist_name",default='h_mass')
    parser.add_argument("--input_file_sig",default='signal.root')
    parser.add_argument("--hist_name_sig",default='h_mass')
    parser.add_argument("--lumi",type=float,default=0.446)
    parser.add_argument("--xs",type=float,default=1000)
    parser.add_argument("--no_sig", action='store_true', default=False)
    parser.add_argument("--rebin",type=int,default=1)
    parser.add_argument("--rebin_signal",type=int,default=1)
    # Kernel option
    parser.add_argument("--signal_mass", type=float, default=350)

    args = parser.parse_args()

    plot_dir = f"plots/gp4hep"
    os.makedirs(plot_dir, exist_ok=True)

    # Signal yield (obtained by hand)
    #signal_yield = 418481
    signal_yield = 186432
    signal_lumiscale = 0.446 * args.xs / signal_yield

    # Load the data
    f = ROOT.TFile(args.input_file)
    h = f.Get(args.hist_name)
    # Normalize to pb/GeV
    h.Rebin(args.rebin)
    bin_width = h.GetBinWidth(1)
    #h.Scale(1.0/(args.lumi*bin_width))
    x_edges=[]
    x=[]
    y=[]
    dy=[]
    xc=[]
    yc=[]
    dyc=[]

    print(f"Number of bins: {h.GetNbinsX()}")
    print(f"Integral after rescaling: {h.Integral()}")

    for i in range(1,h.GetNbinsX()+1):
        if(h.GetBinContent(i)>-1):
            if (h.GetBinContent(i) == 0):
                h.SetBinContent(i, 1e-5)
                h.SetBinError(i, 1e-5)
            x_edges.append(h.GetBinLowEdge(i))
            x.append(h.GetBinCenter(i))
            y.append(h.GetBinContent(i))
            dy.append(h.GetBinError(i))
            xc.append(h.GetBinCenter(i))
            yc.append(h.GetBinContent(i))
            dyc.append(h.GetBinError(i))
    x_edges.append(h.GetBinLowEdge(h.GetNbinsX()+1))

    x_low = x_edges[0]
    x_high = x_edges[-1]
    x = np.array(x)
    y = np.array(y)
    dy = np.array(dy)
    x_edges = np.array(x_edges)
    xc = x
    yc = y
    dyc = dy

    # Load the signal
    x_edges_sig=[]
    x_sig=[]
    y_sig=[]
    dy_sig=[]
    xc_sig=[]
    yc_sig=[]
    dyc_sig=[]

    if args.input_file_sig is not None:
        f_sig = f
        if args.input_file_sig != args.input_file:
            f_sig = ROOT.TFile(args.input_file_sig)
        h_sig = f_sig.Get(args.hist_name_sig)
        signal_integral = h_sig.Integral()
        # Normalize the histogram
        h_sig.Rebin(args.rebin_signal)
        bin_width_sig = h_sig.GetBinWidth(1)
        h_sig.Scale(signal_lumiscale)
        #h_sig.Scale(1.0/(args.lumi*bin_width_sig))

        for i in range(1,h_sig.GetNbinsX()+1):
            if(h_sig.GetBinContent(i)>-1):
                # Add 1e-5 for numerical stability
                if (h_sig.GetBinContent(i) == 0):
                    h_sig.SetBinContent(i, 1e-5)
                    h_sig.SetBinError(i, 1e-5)
                x_edges_sig.append(h_sig.GetBinLowEdge(i))
                x_sig.append(h_sig.GetBinCenter(i))
                y_sig.append(h_sig.GetBinContent(i))
                dy_sig.append(h_sig.GetBinError(i))
                xc_sig.append(h_sig.GetBinCenter(i))
                yc_sig.append(h_sig.GetBinContent(i))
                dyc_sig.append(h_sig.GetBinError(i))

        x_edges_sig.append(h_sig.GetBinLowEdge(h_sig.GetNbinsX()+1))
        x_edges_sig = np.array(x_edges_sig)
        x_sig = np.array(x_sig)
        y_sig = np.array(y_sig)
        dy_sig = np.array(dy_sig)
        xc_sig = x_sig
        yc_sig = y_sig
        dyc_sig = dy_sig


    # Scale to log 
    x_fit = np.log(x)
    x_edges_fit = np.log(x_edges)
    y_fit = np.log(y)
    dy_fit = dy/y
    y_sig_fit = np.log(y_sig)
    dy_sig_fit = dy_sig/y_sig

    alpha = dy/(y * np.log(y) + 1e-10)
    alpha_sig = dy_sig/(y_sig * np.log((y_sig/signal_lumiscale)) + 1e-10)
    f = np.ones_like(alpha)
    f_sig = np.ones_like(alpha_sig)
    # Set first 20 bins to 0.1 
    #f[200:400] = 0.1
    alpha = alpha * f
    alpha_sig = alpha_sig * f_sig


    # Plot the data with the r=1 signal overlaid
    fig, ax = plt.subplots()
    hep.histplot(y_fit, x_edges_fit, yerr=dy_fit, ax=ax, label="Data", histtype="errorbar", color="black")
    hep.histplot(y_sig_fit, x_edges_fit, yerr=dy_sig_fit, label='Signal', color="red", ax=ax)
    ax.set_xlabel("log(mjj)")
    ax.set_ylabel(f"log(Events/{bin_width:.1f} GeV)")
    ax.set_xlim(x_edges_fit[0], x_edges_fit[-1])
    ax.set_ylim(-1, None)
    ax.legend()
    hep.cms.label(data=True, llabel="Private Work", rlabel=r"GPR", ax=ax)
    plt.savefig(f"{plot_dir}/data_signal_prefit.png")

    ######## Background only fit ############
    params_rbf = np.array([1.0, 1.0])
    bounds_rbf = [[1e-3, 1e3], [0.5, 20]]
    print(f"\nFitting background only GPR with RBF kernel, initial params: {params_rbf}")

    result_rbf = MinuitMinimize(
        gp_lml,
        params_rbf,
        args=(x_fit, y_fit, alpha, exponentiated_quadratic),
        bounds=bounds_rbf,
        method='migrad',
    )
    fit_params_rbf = result_rbf.x
    fit_params_rbf_minuit = result_rbf.minuit
    fit_params_rbf_err = fit_params_rbf_minuit.errors

    print(f"Fitted params: {fit_params_rbf}")
    print(f"Fitted params error: {fit_params_rbf_err}")
    print(f"Fitted minuit {fit_params_rbf_minuit}")

    # Get the GPR prediction
    yp_rbf, yp_err_rbf = GP_noise(fit_params_rbf, x_fit[:, None], y_fit, x_fit[:, None], exponentiated_quadratic, alpha)
    chi2_rbf = get_chi2(y_fit, dy_fit, yp_rbf, yp_err_rbf, use_pred_err=True)
    ndof_rbf = len(y_fit)
    print(f"RBF kernel fit chi2/ndof: {chi2_rbf}/{ndof_rbf} = {chi2_rbf/ndof_rbf:.2f}")

    # Draw postfit
    fig, axs = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    hep.histplot(y_fit, x_edges_fit, yerr=dy_fit, ax=axs[0], label="Data", histtype="errorbar", color="black")
    axs[0].plot(x_fit, yp_rbf, 'b-', label='GPR Prediction')
    axs[0].fill_between(x_fit, yp_rbf - yp_err_rbf, yp_rbf + yp_err_rbf, color='blue', alpha=0.2, label='1$\sigma$ Confidence Interval')
    axs[0].set_xlabel("")
    axs[0].set_ylabel(f"log(Events/{bin_width:.1f} GeV)")
    axs[0].legend()
    axs[0].set_ylim(-1, None)
    axs[0].text(0.60, 0.90, f"Background only fit", transform=axs[0].transAxes, fontsize=14)
    axs[0].text(0.60, 0.85, f"RBF Kernel params: l={fit_params_rbf[1]:.2f}, var={fit_params_rbf[0]:.2f}", transform=axs[0].transAxes, fontsize=14)  
    axs[0].text(0.60, 0.80, f"$\\chi^2/ndof=${chi2_rbf:.2f}/{ndof_rbf}={chi2_rbf/ndof_rbf:.2f}", transform=axs[0].transAxes, fontsize=14)
    hep.cms.label(data=True, llabel="Private Work", rlabel=r"GPR Toy Data", ax=axs[0])
    # Pull plot
    pull_rbf = (y_fit - yp_rbf)/np.sqrt(yp_err_rbf**2 + dy_fit**2)
    axs[1].bar(x_fit, pull_rbf, width=x_edges_fit[1:] - x_edges_fit[:-1], color='blue', alpha=0.5, label='Pulls')
    axs[1].axhline(0, color='black', linestyle='--')
    axs[1].set_xlabel("log(mjj)")
    axs[1].set_ylabel("Pulls")
    axs[1].set_ylim(-5, 5)
    axs[1].set_xlim(x_edges_fit[0], x_edges_fit[-1])
    plt.savefig(f"{plot_dir}/data_only_gpr_fit.png")

    ######## Signal only fit ############
    # Informs the priors for the signal + bkg fit
    if args.no_sig:
        print("\nSkipping signal only fit as --no_sig is set")
        sys.exit(0)

    signal_mass = args.signal_mass
    params_signal = np.array([1.0, 1.0, np.log(signal_mass), 1.0])
    bounds_signal = [[1e-3, 1e3], [0.1, 20], [np.log(np.max([150.0, signal_mass-100.0])), np.log(np.min([700.0, signal_mass+100.0]))], [0.1, 5]]

    print(f"\nFitting signal only GPR with stationary signal kernel, initial params: {params_signal}")
    print(f"Bounds: {bounds_signal}")

    result_signal = MinuitMinimize(
        gp_lml,
        params_signal,
        args=(x_fit, y_sig_fit, alpha_sig, stationary_signal),
        bounds=bounds_signal,
        method='migrad',
    )
    fit_params_signal = result_signal.x
    fit_params_signal_minuit = result_signal.minuit
    fit_params_signal_err = fit_params_signal_minuit.errors
    print(f"Fitted params: {fit_params_signal}")
    print(f"Fitted params error: {fit_params_signal_err}")
    print(f"Fitted minuit {fit_params_signal_minuit}")

    # Get the GPR prediction
    yp_signal, yp_err_signal = GP_noise(fit_params_signal, x_fit[:, None], y_sig_fit, x_fit[:, None], stationary_signal, alpha_sig)
    chi2_signal = get_chi2(y_sig_fit, dy_sig_fit, yp_signal, yp_err_signal, use_pred_err=True)
    ndof_signal = len(y_sig_fit)
    print(f"Signal kernel fit chi2/ndof: {chi2_signal}/{ndof_signal} = {chi2_signal/ndof_signal:.2f}")

    # Draw postfit
    fig, axs = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    hep.histplot(y_sig_fit, x_edges_fit, yerr=dy_sig_fit, ax=axs[0], label="Signal", histtype="step", color="red")
    axs[0].plot(x_fit, yp_signal, 'r-', label='GPR Prediction')
    axs[0].fill_between(x_fit, yp_signal - yp_err_signal, yp_signal + yp_err_signal, color='red', alpha=0.2, label='1$\sigma$ Confidence Interval')
    axs[0].set_xlabel("")
    axs[0].set_ylabel(f"log(Events/{bin_width:.1f} GeV)")
    axs[0].legend()
    axs[0].set_xlim(x_edges_fit[0], x_edges_fit[-1])
    axs[0].set_ylim(-1, None)
    axs[0].text(0.65, 0.90, f"Signal only fit", transform=axs[0].transAxes, fontsize=14)
    axs[0].text(0.65, 0.80, f"Signal Kernel params: l={fit_params_signal[1]:.2f}, \nvar={fit_params_signal[0]:.2f}, m={np.exp(fit_params_signal[2]):.1f}, w={fit_params_signal[3]:.2f}", transform=axs[0].transAxes, fontsize=14)
    axs[0].text(0.65, 0.75, f"$\\chi^2/ndof=${chi2_signal:.2f}/{ndof_signal}={chi2_signal/ndof_signal:.2f}", transform=axs[0].transAxes, fontsize=14)
    hep.cms.label(data=True, llabel="Private Work", rlabel=r"GPR", ax=axs[0])
    # Pull plot
    pull_signal = (y_sig_fit - yp_signal)/np.sqrt(yp_err_signal**2 + dy_sig_fit**2)
    axs[1].bar(x_fit, pull_signal, width=x_edges_fit[1:] - x_edges_fit[:-1], color='red', alpha=0.5, label='Pulls')
    axs[1].axhline(0, color='black', linestyle='--')
    axs[1].set_xlabel("log(mjj)")
    axs[1].set_ylabel("Pulls")
    axs[1].set_ylim(-5, 5)
    axs[1].set_xlim(x_edges_fit[0], x_edges_fit[-1])
    plt.savefig(f"{plot_dir}/signal_only_gpr_fit.png")

    ######## Signal + bkg fit ############
    params_rbf_sb = np.array([1.0, 1.0])
    params_rbf_bounds_sb = [[1e-3, 1e3], [0.5, 20]]
    params_signal_sb = np.array([fit_param_signal_i for fit_param_signal_i in fit_params_signal])
    # Let signal bounds drift by around 20% except for amplitude
    params_signal_amplitude_bounds = [1e-3, 1e3]
    fit_params_signal_length_scale = fit_params_signal[1]
    params_signal_length_scale_bounds = [(fit_params_signal_length_scale - np.log(1.2)), (fit_params_signal_length_scale + np.log(1.2))]
    fit_params_signal_mass = fit_params_signal[2]
    params_signal_mass_bounds = [(fit_params_signal_mass - np.log(1.1)), (fit_params_signal_mass + np.log(1.1))]
    fit_params_signal_width = fit_params_signal[3]
    params_signal_width_bounds = [(fit_params_signal_width - np.log(1.2)), (fit_params_signal_width + np.log(1.2))]
    params_signal_bounds_sb = [params_signal_amplitude_bounds, params_signal_length_scale_bounds, params_signal_mass_bounds, params_signal_width_bounds]

    print(f"\nFitting signal + background GPR with combined kernel, initial params: {params_rbf_sb}, {params_signal_sb}")
    print(f"Bounds: {params_rbf_bounds_sb}, {params_signal_bounds_sb}")

    result_rbf_sb = MinuitMinimize(
        gp_lml,
        np.concatenate([params_rbf_sb, params_signal_sb]),
        args=(x_fit, y_fit, alpha, signal_plus_bkg),
        bounds=params_rbf_bounds_sb + params_signal_bounds_sb,
        method='migrad',
    )
    fit_params_rbf_sb = result_rbf_sb.x
    fit_params_rbf_sb_minuit = result_rbf_sb.minuit
    fit_params_rbf_sb_err = fit_params_rbf_sb_minuit.errors
    print(f"Fitted params: {fit_params_rbf_sb}")
    print(f"Fitted params error: {fit_params_rbf_sb_err}")
    print(f"Fitted minuit {fit_params_rbf_sb_minuit}")

    r = fit_params_rbf_sb[2]/fit_params_signal[0]
    r_exp = np.exp(fit_params_rbf_sb[2])/np.exp(fit_params_signal[0])
    print(f"Signal strength r = {r:.3e}")
    print(f"Signal strength r (exp) = {r_exp:.3e}")

    # Get the GPR prediction
    """
    yp_rbf_sb, yp_err_rbf_sb = GP_noise(fit_params_rbf[:2], x_fit[:, None], y_fit, x_fit[:, None], exponentiated_quadratic, alpha)
    yp_signal_sb, yp_err_signal_sb = GP_noise(fit_params_rbf_sb[2:], x_fit[:, None], y_fit, x_fit[:, None], stationary_signal, alpha)
    yp_combined_sb = np.log(np.exp(yp_rbf_sb) + np.exp(yp_signal_sb))
    yp_err_combined_sb = np.sqrt(yp_err_rbf_sb**2 + yp_err_signal_sb**2)
    #yp_combined_sb, yp_err_combined_sb = GP_noise(fit_params_rbf_sb, x_fit[:, None], y_fit, x_fit[:, None], signal_plus_bkg, alpha)
    chi2_rbf_sb = get_chi2(y_fit, dy_fit, yp_combined_sb, yp_err_combined_sb, use_pred_err=True)
    ndof_rbf_sb = len(y_fit)
    print(f"Combined kernel fit chi2/ndof: {chi2_rbf_sb}/{ndof_rbf_sb} = {chi2_rbf_sb/ndof_rbf_sb:.2f}")

    # Draw postfit
    fig, axs = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    hep.histplot(y_fit, x_edges_fit, yerr=dy_fit, ax=axs[0], label="Data", histtype="errorbar", color="black")
    axs[0].plot(x_fit, yp_combined_sb, 'g-', label='GPR Prediction')
    axs[0].fill_between(x_fit, yp_combined_sb - yp_err_combined_sb, yp_combined_sb + yp_err_combined_sb, color='green', alpha=0.2, label='1$\sigma$ Confidence Interval')
    axs[0].set_xlabel("") 
    axs[0].set_ylabel(f"log(Events/{bin_width:.1f} GeV)")
    axs[0].legend()
    axs[0].set_ylim(-1, None)
    axs[0].text(0.55, 0.50, f"Signal + Background fit", transform=axs[0].transAxes, fontsize=14)
    axs[0].text(0.55, 0.45, f"RBF Kernel params: l={fit_params_rbf_sb[1]:.2f}, var={fit_params_rbf_sb[0]:.2f}", transform=axs[0].transAxes, fontsize=14)  
    axs[0].text(0.55, 0.35, f"Signal Kernel params: l={fit_params_rbf_sb[3]:.2f}, \nvar={fit_params_rbf_sb[2]:.2f}, m={np.exp(fit_params_rbf_sb[4]):.1f}, w={fit_params_rbf_sb[5]:.2f}", transform=axs[0].transAxes, fontsize=14)
    axs[0].text(0.55, 0.30, f"$\\chi^2/ndof=${chi2_rbf_sb:.2f}/{ndof_rbf_sb}={chi2_rbf_sb/ndof_rbf_sb:.2f}", transform=axs[0].transAxes, fontsize=14)
    axs[0].text(0.55, 0.25, f"Signal strength r={r:.2f}", transform=axs[0].transAxes, fontsize=14)
    hep.cms.label(data=True, llabel="Private Work", rlabel=r"GPR", ax=axs[0])
    # Pull plot
    pull_rbf_sb = (y_fit - yp_combined_sb)/np.sqrt(yp_err_combined_sb**2 + dy_fit**2)
    axs[1].bar(x_fit, pull_rbf_sb, width=x_edges_fit[1:] - x_edges_fit[:-1], color='green', alpha=0.5, label='Pulls')
    axs[1].axhline(0, color='black', linestyle='--')
    axs[1].set_xlabel("log(mjj)")
    axs[1].set_ylabel("Pulls")
    axs[1].set_ylim(-5, 5)
    axs[1].set_xlim(x_edges_fit[0], x_edges_fit[-1])
    plt.savefig(f"{plot_dir}/data_signal_gpr_fit.png")
    """