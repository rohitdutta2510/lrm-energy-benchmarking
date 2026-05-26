import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# Load data
df = pd.read_csv('/home/rohitdutta/sustainability/CoT-compression/performance/performance_all_40k_new/average_math500.csv')

# Clean column name
df.rename(columns={'gpu_energy (Wh)': 'gpu_energy'}, inplace=True)

# Create figure
fig, ax = plt.subplots(figsize=(10, 7))

# Define colors and markers for each model
models = df['model'].unique()
colors = plt.cm.Set1(np.linspace(0, 1, len(models)))
markers = {'baseline': 'o', 'brief': 's'}

# Plot scatter points by model and prompt type
for i, model in enumerate(models):
    for prompt_type, marker in markers.items():
        subset = df[(df['model'] == model) & (df['prompt_type'] == prompt_type)]
        if not subset.empty:
            ax.scatter(subset['avg_think'], subset['gpu_energy'], 
                      color=colors[i], marker=marker, s=100, alpha=0.8,
                      label=f'{model} ({prompt_type})')

# Calculate and plot regression line
slope, intercept, r_value, p_value, std_err = stats.linregress(df['avg_think'], df['gpu_energy'])
x_line = np.linspace(df['avg_think'].min(), df['avg_think'].max(), 100)
y_line = slope * x_line + intercept
ax.plot(x_line, y_line, 'k--', linewidth=2, label=f'Linear fit (R²={r_value**2:.3f})')

# Labels and formatting
ax.set_xlabel('Average Think Tokens (avg_think)', fontsize=12)
ax.set_ylabel('GPU Energy (Wh)', fontsize=12)
ax.set_title('Impact of Average Think Tokens on GPU Energy Consumption', fontsize=14)
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)

# Add annotation with statistics
textstr = f'Slope: {slope:.4f} Wh/token\nR²: {r_value**2:.3f}\np-value: {p_value:.2e}'
ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('/home/rohitdutta/sustainability/CoT-compression/performance/performance_all_40k_new/think_vs_energy.png', 
            dpi=150, bbox_inches='tight')
plt.show()

print(f"\nRegression Analysis:")
print(f"  Slope: {slope:.4f} Wh per token")
print(f"  Intercept: {intercept:.2f} Wh")
print(f"  R²: {r_value**2:.3f}")
print(f"  p-value: {p_value:.2e}")
print(f"\nPlot saved to: think_vs_energy.png")
