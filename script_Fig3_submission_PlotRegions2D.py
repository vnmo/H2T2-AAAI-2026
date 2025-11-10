import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['mathtext.fontset'] = 'cm'           # Use Computer Modern
plt.rcParams['font.family'] = 'serif'             # Serif matches LaTeX

# Create figure and axis
fig, ax = plt.subplots(figsize=(6, 6),dpi=300)

# Axis ranges
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.tick_params(axis='both', labelsize=12)
ax.set_xlabel(r'$\theta_{l}$', fontsize=16, labelpad=-12)
ax.set_ylabel(r'$\theta_{u}$', fontsize=16, labelpad=-8)
ax.set_aspect('equal')

# Diagonal line theta1 = theta2
theta = np.linspace(0, 1, 100)
#ax.plot(theta, theta, 'k-', linewidth=1)

# Invalid region below the diagonal
ax.fill_between(theta, 0, theta, color='#d9d9d9', alpha=0.6)

# Random point on y-axis
theta2_p1 = 0.4
ax.plot(0, theta2_p1, 'go')

# Boundary lines
for spine in ax.spines.values():
    spine.set_visible(False)

ax.plot([0, 0], [0, theta2_p1], color='#339933', linewidth=1.5)
ax.plot([0, 0], [theta2_p1, 1], color='#cc9900', linewidth=1.5)
ax.plot([0, theta2_p1], [1, 1], color='#cc9900', linewidth=1.5)
ax.plot([theta2_p1, 1], [1, 1], color='#3399cc', linewidth=1.5)
ax.plot([1, 1], [0, 1], 'k-', linewidth=1.5)
ax.plot([0, 1], [0, 0], 'k-', linewidth=1.5)

# Diagonal line theta1 = theta2
theta = np.linspace(0, theta2_p1, 100)
ax.plot(theta, theta, '-',color='#339933', linewidth=1.5)

theta = np.linspace(theta2_p1,1, 100)
ax.plot(theta, theta, '-',color='#3399cc', linewidth=1.5)

# Horizontal line from p1 to diagonal (theta1 = theta2) at theta1 = theta2 = theta2_p1
ax.plot([0, theta2_p1], [theta2_p1, theta2_p1], '--',color='#cc9900', linewidth=1.5)

# Vertical line from the intersection point to theta2 = 1
ax.plot([theta2_p1, theta2_p1], [theta2_p1, 1],'--', color='#3399cc', linewidth=1.5)

# Shade and label the 3 regions
# Bottom triangle
bottom_x = [0, theta2_p1, 0]
bottom_y = [0, theta2_p1, theta2_p1]
ax.fill(bottom_x, bottom_y, color='#b3ffb3', alpha=0.2)
#ax.text(theta2_p1 * 0.45, theta2_p1 * 0.65, 'Region 1\n'+r'$\theta_l\leq\theta_u\leq f_t$' + '\n'+r'$h_l(x_t)=1$', fontsize=12, ha='center')

# Upper triangle
top_x = [theta2_p1, theta2_p1, 1]
top_y = [theta2_p1, 1, 1]
ax.fill(top_x, top_y, color='#b3d9ff', alpha=0.2)
#ax.text(theta2_p1 * 1.5, (theta2_p1 + 1) / 1.7, 'Region 3\n'+r'$f_t<\theta_l\leq\theta_u$' + '\n'+r'$h_l(x_t)=0$', fontsize=12, ha='center')
#ax.text(theta2_p1 * 1.5, theta2_p1 * 0.65, 'Region 4\n'+r'$\theta_l>\theta_u$' + '\n'+'Invalid region', fontsize=12,ha='center')


# Middle rectangle
mid_x = [0, 0, theta2_p1, theta2_p1]
mid_y = [theta2_p1, 1, 1, theta2_p1]
ax.fill(mid_x, mid_y, color='#ffdf99', alpha=0.2)
#ax.text(theta2_p1 * 0.45, (theta2_p1 + 1) / 1.7, 'Region 2\n'+r'$\theta_l\leq f_t<\theta_u$' + '\n'+'Ambiguous; Offload', fontsize=12, ha='center')


# Region 1: Negative
ax.annotate('Region 1 - ' + r'$\vec{\theta}: f_t<\theta_l\leq\theta_u,\,h_l(x_t)=0$',
            xy=(theta2_p1 * 1.8, 0.85),
            xytext=(1.1, 0.78),
            arrowprops=dict(arrowstyle="->",linestyle='--', linewidth=1),
            fontsize=12, ha='left')

# Region 2: Ambiguous
ax.annotate('Region 2 - ' + r'$\vec{\theta}: \theta_l\leq f_t<\theta_u,\,$Ambiguous; Offload',
            xy=(theta2_p1 * 0.5, 0.6),
            xytext=(1.1, 0.53),
            arrowprops=dict(arrowstyle="->",linestyle='--', linewidth=1),
            fontsize=12, ha='left')

# Region 3: Positive
ax.annotate('Region 3 - ' + r'$\vec{\theta}: \theta_l\leq\theta_u\leq f_t,\,h_l(x_t)=1$',
            xy=(theta2_p1 * 0.5, 0.35),  # point inside region
            xytext=(1.1, 0.28),                     # text location outside
            arrowprops=dict(arrowstyle="->",linestyle='--', linewidth=1),
            fontsize=12, ha='left')

# Region 4: Invalid
ax.annotate('Region 4 - ' + r'$\vec{\theta}: \theta_l>\theta_u,\,$Invalid region',
            xy=(theta2_p1 * 1.8, 0.1),
            xytext=(1.1, 0.03),
            textcoords='data',
            arrowprops=dict(arrowstyle="->",linestyle='--', linewidth=1),
            fontsize=12, ha='left')


ax.text(theta2_p1 * 1.5, (theta2_p1 + 1) / 1.9, '1', fontsize=12, ha='center')
ax.text(theta2_p1 * 0.3, (theta2_p1 + 1) / 1.9, '2', fontsize=12, ha='center')
ax.text(theta2_p1 * 0.3, theta2_p1 * 0.45, '3', fontsize=12, ha='center')
ax.text(theta2_p1 * 1.5, theta2_p1 * 0.45, '4', fontsize=12,ha='center')

ax.text(0.03, theta2_p1+0.08, r'$f_t$', fontsize=16)

plt.grid(True)
plt.tight_layout()
plt.show()



