import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Define the state space grid
x = np.linspace(-3, 3, 12)
y = np.linspace(-3, 3, 12)
X, Y = np.meshgrid(x, y)

# 1. Define nonlinear dynamics V_p with attractor in middle, divergent outside, and spin
def V_p(x, y):
    """Nonlinear dynamics: attractive inside circle, divergent outside, with rotational component"""
    r_squared = x**2 + y**2
    r = np.sqrt(r_squared + 1e-10)  # Add small epsilon to avoid division by zero
    r_threshold = 1.5  # Transition radius
    
    # Create a scaling factor: negative inside (attractive), positive outside (repulsive)
    scale = (r - r_threshold)
    
    # Radial component (vectorized)
    dx_radial = scale * x / r
    dy_radial = scale * y / r
    
    # Add rotational (spin) component
    spin_strength = 0.5
    dx_spin = -spin_strength * y
    dy_spin = spin_strength * x
    
    dx = dx_radial + dx_spin
    dy = dy_radial + dy_spin
    
    return dx, dy

# 2. Define alpha function α(s) ∈ [0, 1]
# Alpha is 0 in middle and 1 in 3 corners with unstructured level sets
def alpha(x, y):
    """Weighting function: 0 at center, 1 in 3 corners, with unstructured level sets"""
    # Distance from center
    r = np.sqrt(x**2 + y**2)
    
    # Base: increases with distance from center
    base_alpha = 1 - np.exp(-r**2 / 10.0)
    
    # Add asymmetry to make level sets unstructured
    # Use a combination of different functions to break symmetry
    angle = np.arctan2(y, x)
    asymmetry = 0.3 * np.sin(3 * angle) * np.exp(-r / 2.0)
    
    # Modulate with position-dependent terms for more irregular structure
    irregular = 0.15 * np.sin(x * 1.5) * np.cos(y * 1.2)
    
    # Combine and clip to [0, 1]
    alpha_val = base_alpha + asymmetry + irregular
    alpha_val = np.clip(alpha_val, 0, 1)
    
    return alpha_val

# 3. Define μ (goal state) at center where α = 0
mu = np.array([-0.75, -0.5])  # Point at center where alpha=0

# Define b_g(s) = μ - s
def b_g(x, y, mu):
    """Goal-directed vector field"""
    dx = mu[0] - x
    dy = mu[1] - y
    return dx, dy

# Compute vector fields on the grid
Vp_x, Vp_y = V_p(X, Y)
alpha_vals = alpha(X, Y)
bg_x, bg_y = b_g(X, Y, mu)

# 4. Define combined vector field V_t = (1-α)*V_p + α*b_g
Vt_x = (1 - alpha_vals) * Vp_x + alpha_vals * bg_x
Vt_y = (1 - alpha_vals) * Vp_y + alpha_vals * bg_y

# Create figure with 4 subplots in a row
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

# Plot 1: V_p - Nonlinear dynamics
ax1 = axes[0]
ax1.quiver(X, Y, Vp_x, Vp_y, alpha=0.7, scale=15, width=0.006)
ax1.set_title(r'$V_p$: Nonlinear Dynamics', fontsize=14)
ax1.set_xlabel('$s_1$', fontsize=12)
ax1.set_ylabel('$s_2$', fontsize=12)
ax1.set_xticklabels([])
ax1.set_yticklabels([])
ax1.grid(True, alpha=0.3)
ax1.set_aspect('equal')

# Plot 2: α(s) - Weighting function with color coding
ax2 = axes[1]
contour = ax2.contourf(X, Y, alpha_vals, levels=20, cmap='viridis')
cbar = plt.colorbar(contour, ax=ax2)
cbar.set_label(r'$\alpha(s)$', fontsize=12)
ax2.set_title(r'$\alpha(s)$ ', fontsize=14)
ax2.set_xlabel('$s_1$', fontsize=12)
ax2.set_xticklabels([])
ax2.set_yticklabels([])
ax2.plot(mu[0], mu[1], 'r*', markersize=15, label=r'$\bar{s}$')
ax2.legend(fontsize=10)
ax2.set_aspect('equal')

# Plot 3: b_g(s) = \bar{s} - s - Goal-directed vector field
ax3 = axes[2]
ax3.quiver(X, Y, bg_x, bg_y, alpha=0.7, color='orange', scale=15, width=0.006)
ax3.plot(mu[0], mu[1], 'r*', markersize=15, label=r'$\bar{s}$ ')
ax3.set_title(r'$b(s) = \bar{s} - s$: Linear Attractor', fontsize=14)
ax3.set_xlabel('$s_1$', fontsize=12)
ax3.set_xticklabels([])
ax3.set_yticklabels([])
ax3.grid(True, alpha=0.3)
ax3.legend(fontsize=10)
ax3.set_aspect('equal')

# Plot 4: V_t = (1-α)*V_p + α*b_g - Combined vector field
ax4 = axes[3]
ax4.quiver(X, Y, Vt_x, Vt_y, alpha=0.7, color='purple', scale=15, width=0.006)
ax4.plot(mu[0], mu[1], 'r*', markersize=15, label=r'$\bar{s}$ ')
ax4.set_title(r'$V_f = (1-\alpha) V_p + \alpha \cdot b$', fontsize=14)
ax4.set_xlabel('$s_1$', fontsize=12)
ax4.set_xticklabels([])
ax4.set_yticklabels([])
ax4.grid(True, alpha=0.3)
ax4.legend(fontsize=10)
ax4.set_aspect('equal')

plt.tight_layout()
plt.savefig('vector_fields.png', dpi=150, bbox_inches='tight')
print("Plot saved as 'vector_fields.png'")
