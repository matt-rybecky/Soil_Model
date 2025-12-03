"""
MCMC Visualization Functions
============================

Visualization utilities for MCMC results including:
- Model predictions with confidence envelopes
- Parameter posterior distributions
- Convergence diagnostics
- Trace plots

Author: MCMC Visualization for Soil Evaporation Research
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Dict, Optional, Any


def create_comparison_plot_with_envelope(mcmc_results, target_data, fitting_config) -> Figure:
    """
    Create model vs target comparison plot with 95% confidence envelope
    
    Args:
        mcmc_results: MCMCResults object with prediction envelope
        target_data: Target data DataFrame
        fitting_config: Parameter fitting configuration
        
    Returns:
        Matplotlib figure with comparison plots
    """
    fig = Figure(figsize=(12, 6))
    
    # Get target data
    target_depths = target_data['depth'].values
    target_d18O = target_data['d18O'].values
    target_D17O = target_data['D17O'].values
    
    # Get uncertainties if available
    has_uncertainties = all(col in target_data.columns 
                          for col in ['depth_uncertainty', 'd18O_uncertainty', 'D17O_uncertainty'])
    
    if has_uncertainties:
        depth_unc = target_data['depth_uncertainty'].values
        d18O_unc = target_data['d18O_uncertainty'].values
        D17O_unc = target_data['D17O_uncertainty'].values
    
    # Create subplots
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)
    
    # Check if we have prediction envelope
    if mcmc_results.prediction_envelope and 'd18O_median' in mcmc_results.prediction_envelope:
        envelope = mcmc_results.prediction_envelope
        pred_depths = envelope['depths']
        
        # Plot d18O with envelope
        ax1.fill_betweenx(pred_depths,
                         envelope['d18O_lower'], envelope['d18O_upper'],
                         alpha=0.3, color='blue', label='95% Confidence')
        ax1.plot(envelope['d18O_median'], pred_depths, 
                'b-', linewidth=2, label='Median prediction')
        
        # Plot D17O with envelope  
        ax2.fill_betweenx(pred_depths,
                         envelope['D17O_lower'], envelope['D17O_upper'],
                         alpha=0.3, color='blue', label='95% Confidence')
        ax2.plot(envelope['D17O_median'], pred_depths,
                'b-', linewidth=2, label='Median prediction')
    
    # Add target data with error bars
    if has_uncertainties:
        # Create rectangle patches for uncertainty boxes
        for i in range(len(target_depths)):
            # d18O uncertainty rectangle
            from matplotlib.patches import Rectangle
            rect1 = Rectangle((target_d18O[i] - d18O_unc[i], 
                              target_depths[i] - depth_unc[i]),
                             2 * d18O_unc[i], 2 * depth_unc[i],
                             alpha=0.2, color='red', linewidth=0)
            ax1.add_patch(rect1)
            
            # D17O uncertainty rectangle
            rect2 = Rectangle((target_D17O[i] - D17O_unc[i],
                              target_depths[i] - depth_unc[i]),
                             2 * D17O_unc[i], 2 * depth_unc[i],
                             alpha=0.2, color='red', linewidth=0)
            ax2.add_patch(rect2)
        
        # Plot data points on top
        ax1.plot(target_d18O, target_depths, 'ro', markersize=6, 
                label='Target data', markeredgecolor='darkred', markerfacecolor='red')
        ax2.plot(target_D17O, target_depths, 'ro', markersize=6,
                label='Target data', markeredgecolor='darkred', markerfacecolor='red')
    else:
        # Simple points without uncertainties
        ax1.plot(target_d18O, target_depths, 'ro-', markersize=6, 
                label='Target data', markeredgecolor='darkred')
        ax2.plot(target_D17O, target_depths, 'ro-', markersize=6,
                label='Target data', markeredgecolor='darkred')
    
    # Format d18O plot
    ax1.set_xlabel('δ¹⁸O (‰)', fontsize=11)
    ax1.set_ylabel('Depth (cm)', fontsize=11)
    ax1.set_title('δ¹⁸O Profile Comparison', fontsize=12, fontweight='bold')
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=9)
    
    # Format D17O plot
    ax2.set_xlabel("Δ'¹⁷O (per meg)", fontsize=11)
    ax2.set_ylabel('Depth (cm)', fontsize=11)
    ax2.set_title("Δ'¹⁷O Profile Comparison", fontsize=12, fontweight='bold')
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=9)
    
    # Add convergence indicator
    if mcmc_results.convergence_diagnostics['converged']:
        fig.suptitle('MCMC Model Fit with 95% Confidence Envelope (Converged)', 
                    fontsize=13, fontweight='bold', color='green')
    else:
        max_rhat = mcmc_results.convergence_diagnostics['max_r_hat']
        fig.suptitle(f'MCMC Model Fit with 95% Confidence Envelope (R̂={max_rhat:.3f})', 
                    fontsize=13, fontweight='bold', color='orange')
    
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    return fig


def create_parameter_posterior_plots(mcmc_results, active_params) -> Figure:
    """
    Create posterior distribution plots for all parameters
    
    Args:
        mcmc_results: MCMCResults object
        active_params: List of parameter names
        
    Returns:
        Matplotlib figure with posterior distributions
    """
    n_params = len(active_params)
    n_cols = min(3, n_params)
    n_rows = (n_params + n_cols - 1) // n_cols
    
    fig = Figure(figsize=(5 * n_cols, 4 * n_rows))
    
    # Get posterior samples
    posterior = mcmc_results.get_posterior_samples()
    
    for i, param in enumerate(active_params):
        ax = fig.add_subplot(n_rows, n_cols, i + 1)
        
        # Get parameter samples
        param_samples = posterior[:, i]
        
        # Plot histogram
        ax.hist(param_samples, bins=50, density=True, alpha=0.6, 
               color='blue', edgecolor='black', linewidth=0.5)
        
        # Add KDE
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(param_samples)
        x_range = np.linspace(param_samples.min(), param_samples.max(), 200)
        ax.plot(x_range, kde(x_range), 'r-', linewidth=2, label='KDE')
        
        # Add vertical lines for statistics
        median = np.median(param_samples)
        ci_low, ci_high = np.percentile(param_samples, [2.5, 97.5])
        
        ax.axvline(median, color='green', linestyle='--', linewidth=2, label=f'Median: {median:.3g}')
        ax.axvline(ci_low, color='red', linestyle=':', linewidth=1.5)
        ax.axvline(ci_high, color='red', linestyle=':', linewidth=1.5, 
                  label=f'95% CI: [{ci_low:.3g}, {ci_high:.3g}]')
        
        # Format plot
        ax.set_xlabel(param, fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'Posterior: {param}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # Add ESS and R-hat info if available
        if param in mcmc_results.effective_sample_sizes:
            ess = mcmc_results.effective_sample_sizes[param]
            rhat = mcmc_results.convergence_diagnostics['r_hat'].get(param, None)
            
            info_text = f'ESS: {ess:.0f}'
            if rhat:
                info_text += f'\nR̂: {rhat:.3f}'
            
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                   fontsize=8, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle(f'Parameter Posterior Distributions (Prior: {mcmc_results.prior_type})',
                fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    return fig


def create_trace_plots(mcmc_results, active_params, max_params=6) -> Figure:
    """
    Create trace plots for MCMC chains
    
    Args:
        mcmc_results: MCMCResults object
        active_params: List of parameter names
        max_params: Maximum number of parameters to plot
        
    Returns:
        Matplotlib figure with trace plots
    """
    # Limit number of parameters to plot
    params_to_plot = active_params[:max_params]
    n_params = len(params_to_plot)
    
    fig = Figure(figsize=(12, 2.5 * n_params))
    
    for i, param in enumerate(params_to_plot):
        # Trace plot
        ax1 = fig.add_subplot(n_params, 2, 2*i + 1)
        
        # Plot each chain separately
        for chain_id in range(mcmc_results.n_chains):
            chain_samples = mcmc_results.chains[chain_id, :, i]
            ax1.plot(chain_samples, alpha=0.7, linewidth=0.5, 
                    label=f'Chain {chain_id+1}')
        
        ax1.set_ylabel(param, fontsize=10)
        ax1.set_xlabel('Iteration', fontsize=10)
        ax1.set_title(f'Trace Plot: {param}', fontsize=11, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        if i == 0:
            ax1.legend(fontsize=8, loc='upper right')
        
        # Density plot by chain
        ax2 = fig.add_subplot(n_params, 2, 2*i + 2)
        
        for chain_id in range(mcmc_results.n_chains):
            chain_samples = mcmc_results.chains[chain_id, :, i]
            ax2.hist(chain_samples, bins=30, alpha=0.5, density=True,
                    label=f'Chain {chain_id+1}')
        
        ax2.set_xlabel(param, fontsize=10)
        ax2.set_ylabel('Density', fontsize=10)
        ax2.set_title(f'Density by Chain: {param}', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add R-hat value
        if param in mcmc_results.convergence_diagnostics['r_hat']:
            rhat = mcmc_results.convergence_diagnostics['r_hat'][param]
            color = 'green' if rhat < 1.01 else 'orange' if rhat < 1.05 else 'red'
            ax2.text(0.98, 0.98, f'R̂={rhat:.3f}', transform=ax2.transAxes,
                    fontsize=10, color=color, fontweight='bold',
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    fig.suptitle('MCMC Chain Diagnostics', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    return fig


def create_correlation_matrix_plot(mcmc_results, active_params) -> Figure:
    """
    Create parameter correlation matrix plot
    
    Args:
        mcmc_results: MCMCResults object
        active_params: List of parameter names
        
    Returns:
        Matplotlib figure with correlation matrix
    """
    # Get posterior samples
    posterior = mcmc_results.get_posterior_samples()
    
    # Calculate correlation matrix
    corr_matrix = np.corrcoef(posterior.T)
    
    # Create figure
    fig = Figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    
    # Create heatmap
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    
    # Set ticks and labels
    ax.set_xticks(range(len(active_params)))
    ax.set_yticks(range(len(active_params)))
    ax.set_xticklabels(active_params, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(active_params, fontsize=9)
    
    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Correlation', fontsize=10)
    
    # Add correlation values
    for i in range(len(active_params)):
        for j in range(len(active_params)):
            text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                         ha='center', va='center', fontsize=8,
                         color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black')
    
    ax.set_title('Parameter Correlation Matrix', fontsize=12, fontweight='bold')
    fig.tight_layout()
    
    return fig


def create_convergence_summary_plot(mcmc_results, active_params) -> Figure:
    """
    Create convergence diagnostics summary plot
    
    Args:
        mcmc_results: MCMCResults object
        active_params: List of parameter names
        
    Returns:
        Matplotlib figure with convergence summary
    """
    fig = Figure(figsize=(12, 8))
    
    # R-hat values
    ax1 = fig.add_subplot(221)
    params = list(mcmc_results.convergence_diagnostics['r_hat'].keys())
    rhats = list(mcmc_results.convergence_diagnostics['r_hat'].values())
    
    colors = ['green' if r < 1.01 else 'orange' if r < 1.05 else 'red' for r in rhats]
    bars = ax1.barh(range(len(params)), rhats, color=colors)
    ax1.set_yticks(range(len(params)))
    ax1.set_yticklabels(params, fontsize=9)
    ax1.axvline(1.01, color='green', linestyle='--', label='Target (1.01)')
    ax1.set_xlabel('R-hat (Gelman-Rubin)', fontsize=10)
    ax1.set_title('Convergence: R-hat Values', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Effective sample sizes
    ax2 = fig.add_subplot(222)
    params_ess = list(mcmc_results.effective_sample_sizes.keys())
    ess_values = list(mcmc_results.effective_sample_sizes.values())
    
    colors_ess = ['green' if e > 100 else 'orange' if e > 50 else 'red' for e in ess_values]
    ax2.barh(range(len(params_ess)), ess_values, color=colors_ess)
    ax2.set_yticks(range(len(params_ess)))
    ax2.set_yticklabels(params_ess, fontsize=9)
    ax2.axvline(100, color='green', linestyle='--', label='Target (100)')
    ax2.set_xlabel('Effective Sample Size', fontsize=10)
    ax2.set_title('Effective Sample Sizes', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Acceptance rates by chain
    ax3 = fig.add_subplot(223)
    chains = list(mcmc_results.acceptance_rates.keys())
    rates = list(mcmc_results.acceptance_rates.values())
    
    colors_acc = ['green' if 0.15 < r < 0.35 else 'orange' for r in rates]
    ax3.bar(chains, [r*100 for r in rates], color=colors_acc)
    ax3.axhline(23.4, color='green', linestyle='--', label='Optimal (23.4%)')
    ax3.set_xlabel('Chain ID', fontsize=10)
    ax3.set_ylabel('Acceptance Rate (%)', fontsize=10)
    ax3.set_title('Acceptance Rates by Chain', fontsize=11, fontweight='bold')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Summary text
    ax4 = fig.add_subplot(224)
    ax4.axis('off')
    
    summary_text = f"""
MCMC Summary
{'='*30}

Chains: {mcmc_results.n_chains}
Warmup: {mcmc_results.n_warmup} samples/chain
Production: {mcmc_results.n_samples} samples/chain
Total samples: {mcmc_results.n_chains * mcmc_results.n_samples}

Prior type: {mcmc_results.prior_type}
Runtime: {mcmc_results.runtime_seconds:.1f} seconds

Convergence: {'✓ Yes' if mcmc_results.convergence_diagnostics['converged'] else '✗ No'}
Max R-hat: {mcmc_results.convergence_diagnostics['max_r_hat']:.3f}
Min ESS: {min(mcmc_results.effective_sample_sizes.values()):.0f}
Mean acceptance: {np.mean(list(mcmc_results.acceptance_rates.values()))*100:.1f}%
"""
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
            fontsize=10, fontfamily='monospace',
            verticalalignment='top')
    
    fig.suptitle('MCMC Convergence Diagnostics', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    return fig