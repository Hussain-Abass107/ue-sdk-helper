import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from scipy.interpolate import griddata
from matplotlib.colors import LinearSegmentedColormap

# Color palette
KEY_LIME = "#EBF38B"
INDIGO = "#16425B"
INDIGO_50 = "#8AA0AD"
KEPPEL = "#16D5C2"
KEPPEL_50 = "#8AEAE1"
BLACK = "#000000"
GREY_80 = "#333333"

# Custom color palette for GP plots
CUSTOM_COLORS = [INDIGO, KEPPEL, KEY_LIME]

# Create a colormap from the custom colors
CUSTOM_COLORMAP = LinearSegmentedColormap.from_list("custom", CUSTOM_COLORS, N=256)

# Confidence interval constants
CONFIDENCE_95_ZSCORE = 1.96  # z-score for 95% confidence interval
CONFIDENCE_99_ZSCORE = 2.58  # z-score for 99% confidence interval


def create_1d_confidence_plot(inputs_df, outputs_df, input_col, target_col='prediction', 
                             figsize=(5.5, 4.5), confidence_level=99, colors=None):
    """
    Create 1D matplotlib plot with confidence intervals following the exact method
    
    Parameters:
    - inputs_df: DataFrame with input variables
    - outputs_df: DataFrame with output variables
    - input_col: Column name for the input variable
    - target_col: Column name for the target variable
    - figsize: Figure size
    - confidence_level: Confidence level (95 or 99)
    - colors: Custom color palette
    """
    if colors is None:
        colors = CUSTOM_COLORS
    
    # Get confidence z-score
    if confidence_level == 95:
        z_score = CONFIDENCE_95_ZSCORE
    elif confidence_level == 99:
        z_score = CONFIDENCE_99_ZSCORE
    else:
        raise ValueError("confidence_level must be 95 or 99")
    
    # Sort data by input column for proper plotting
    sorted_indices = np.argsort(inputs_df[input_col])
    X_test = inputs_df[input_col].iloc[sorted_indices].values
    y_pred = outputs_df[target_col].iloc[sorted_indices].values
    y_std = outputs_df['uncertainty'].iloc[sorted_indices].values
    
    plt.figure(figsize=figsize)
    
    # Fill between for confidence interval (exact method - red)
    plt.fill_between(
        X_test,
        (y_pred - z_score * y_std),
        (y_pred + z_score * y_std),
        color="red",
        alpha=0.25,
        label="Model Confidence Interval",
    )
    
    # Plot mean prediction (exact method - red)
    plt.plot(X_test, y_pred, c="red", linewidth=2, label="Model Mean Prediction")
    
    # No individual points plotted (as requested)
    
    plt.xlabel(input_col)
    plt.ylabel(target_col)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    return plt.gcf()


def create_matplotlib_contour(inputs_df, outputs_df, input_cols, target_col='prediction', 
                             figsize=(15, 6), colors=None, resolution=100, n_contours=60):
    """
    Create pure matplotlib contour plot using the exact method from gp_hartmann6.py
    but with custom colors
    """
    if colors is None:
        colors = CUSTOM_COLORS
    
    if len(input_cols) != 2:
        raise ValueError("input_cols must contain exactly 2 column names")
    
    x1_name, x2_name = input_cols
    
    # Since we're using grid data, we can reshape directly without interpolation
    # The CSV contains the exact grid predictions from gp_hartmann6.py
    resolution = int(np.sqrt(len(inputs_df)))  # Calculate resolution from data length
    
    # Reshape the data to grid format (exact same as gp_hartmann6.py)
    y_pred_grid = outputs_df[target_col].values.reshape(resolution, resolution)
    
    # Get uncertainty if available
    if 'uncertainty' in outputs_df.columns:
        sigma_grid = outputs_df['uncertainty'].values.reshape(resolution, resolution)
    else:
        sigma_grid = None
    
    # Create coordinate grids (same as gp_hartmann6.py)
    x1_range = np.linspace(0, 1, resolution)
    x2_range = np.linspace(0, 1, resolution)
    X1, X2 = np.meshgrid(x1_range, x2_range)
    
    # Create the plot (exact same structure as gp_hartmann6.py)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Prediction contour with custom colormap
    contour1 = ax1.contourf(X1, X2, y_pred_grid, levels=n_contours, cmap=CUSTOM_COLORMAP)
    ax1.contour(X1, X2, y_pred_grid, levels=n_contours, colors='black', alpha=0.3, linewidths=0.5)
    ax1.set_xlabel(x1_name)
    ax1.set_ylabel(x2_name)
    ax1.set_title(f'GP Predictions: {x1_name} vs {x2_name}')
    plt.colorbar(contour1, ax=ax1, label='Predicted Value')
    
    # Uncertainty contour with custom colormap
    if sigma_grid is not None:
        contour2 = ax2.contourf(X1, X2, sigma_grid, levels=n_contours, cmap=CUSTOM_COLORMAP)
        ax2.contour(X1, X2, sigma_grid, levels=n_contours, colors='black', alpha=0.3, linewidths=0.5)
        ax2.set_xlabel(x1_name)
        ax2.set_ylabel(x2_name)
        ax2.set_title(f'GP Uncertainty: {x1_name} vs {x2_name}')
        plt.colorbar(contour2, ax=ax2, label='Uncertainty (σ)')
    else:
        ax2.text(0.5, 0.5, 'No uncertainty data available', 
                transform=ax2.transAxes, ha='center', va='center', fontsize=14)
        ax2.set_title('GP Uncertainty: Not Available')
    
    plt.tight_layout()
    return fig


def create_single_plot(inputs_df, outputs_df, input_col, target_col='prediction', 
                      figsize=(5.5, 4.5), colors=None):
    """
    Create single variable plot showing GP mean with confidence intervals
    
    Parameters:
    - inputs_df: DataFrame with input variables
    - outputs_df: DataFrame with output variables
    - input_col: Column name for the input variable
    - target_col: Column name for the target variable
    - figsize: Figure size
    - colors: Custom color palette (uses CUSTOM_COLORS if None)
    """
    if colors is None:
        colors = CUSTOM_COLORS
    
    # Sort data by input column for proper plotting
    sorted_indices = np.argsort(inputs_df[input_col])
    X_test = inputs_df[input_col].iloc[sorted_indices].values
    y_pred = outputs_df[target_col].iloc[sorted_indices].values
    y_std = outputs_df['uncertainty'].iloc[sorted_indices].values
    
    plt.figure(figsize=figsize)
    
    # Fill between for confidence interval (red)
    plt.fill_between(
        X_test,
        (y_pred - CONFIDENCE_99_ZSCORE * y_std),
        (y_pred + CONFIDENCE_99_ZSCORE * y_std),
        color="red",
        alpha=0.25,
        label="Model Confidence Interval",
    )
    
    # Plot mean prediction (red)
    plt.plot(X_test, y_pred, c="red", linewidth=2, label="Model Mean Prediction")
    
    plt.xlabel(input_col)
    plt.ylabel(target_col)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    return plt.gcf()


def plot_data(inputs_df, outputs_df, contour_pairs=None, single_vars=None, 
              target_cols=None, colors=None, save_prefix="plot", use_matplotlib_contour=True,
              n_contours=60, confidence_1d_plots=None):
    """
    General plotting function for any dataset
    
    Parameters:
    - inputs_df: DataFrame with input variables
    - outputs_df: DataFrame with output variables
    - contour_pairs: List of tuples with column names for contour plots [(col1, col2), ...]
    - single_vars: List of column names for single variable plots
    - target_cols: List of target columns to plot (default: all output columns)
    - colors: Custom color palette
    - save_prefix: Prefix for saved files
    - use_matplotlib_contour: If True, use pure matplotlib contour
    - n_contours: Number of contour levels for mean function plots
    - confidence_1d_plots: List of column names for 1D confidence interval plots
    """
    if colors is None:
        colors = CUSTOM_COLORS
    
    if target_cols is None:
        target_cols = outputs_df.columns.tolist()
    
    if contour_pairs is None:
        contour_pairs = []
    if single_vars is None:
        single_vars = []
    if confidence_1d_plots is None:
        confidence_1d_plots = []
    
    print(f"Generating plots with color palette: {colors}")
    print(f"Target columns: {target_cols}")
    print(f"Contour pairs: {contour_pairs}")
    print(f"Single variables: {single_vars}")
    print(f"1D confidence plots: {confidence_1d_plots}")
    print(f"Using matplotlib contour: {use_matplotlib_contour}")
    
    saved_files = []
    
    # Generate contour plots
    for i, (col1, col2) in enumerate(contour_pairs):
        for target_col in target_cols:
            print(f"\nCreating contour plot: {col1} vs {col2} for {target_col}")
            
            if use_matplotlib_contour:
                # Use pure matplotlib contour
                fig = create_matplotlib_contour(inputs_df, outputs_df, [col1, col2], 
                                              target_col=target_col, colors=colors, n_contours=n_contours)
                filename = f'{save_prefix}_matplotlib_contour_{col1}_{col2}_{target_col}.png'
            
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            saved_files.append(filename)
            plt.show()
    
    # Generate 1D confidence interval plots
    for input_col in confidence_1d_plots:
        for target_col in target_cols:
            print(f"\nCreating 1D confidence plot: {input_col} vs {target_col}")
            
            # Create both 95% and 99% confidence plots
            for confidence_level in [95, 99]:
                fig = create_1d_confidence_plot(inputs_df, outputs_df, input_col, 
                                              target_col=target_col, confidence_level=confidence_level, colors=colors)
                
                filename = f'{save_prefix}_1d_confidence_{confidence_level}_{input_col}_{target_col}.png'
                plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
                saved_files.append(filename)
                plt.show()
    
    # Generate single variable plots
    for i, input_col in enumerate(single_vars):
        for target_col in target_cols:
            print(f"\nCreating single plot: {input_col} vs {target_col}")
            
            fig = create_single_plot(inputs_df, outputs_df, input_col, 
                                   target_col=target_col, colors=colors)
            
            filename = f'{save_prefix}_single_{input_col}_{target_col}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            saved_files.append(filename)
            plt.show()
    
    print(f"\nAll plots generated! Saved {len(saved_files)} files:")
    for filename in saved_files:
        print(f"- {filename}")
    
    return saved_files