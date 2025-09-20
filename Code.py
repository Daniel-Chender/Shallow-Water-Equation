import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
import os

# Make folder for pics
os.makedirs('figures', exist_ok=True)

# Params
g = 9.81
r = 0.003  # from Semester Project.pdf
lam = 3.2e-6  # wind stress factor
lat = 60  # latitude
f = 2 * 7.2921e-5 * np.sin(np.radians(lat))  # Coriolis
dt = 10
nx, ny = 40, 20  # grid size
dx = 1000
dy = 1000
t_steps = 200  # total steps

# Read bathymetry from data.txt
def get_bathymetry():
    # Read the data file, assuming space-separated values
    h = np.loadtxt('data.txt', delimiter='\t')  # using tab delimiter as per data format
    # Check if dimensions match (should be 40x20 as per project)
    if h.shape != (ny, nx):
        # Reshape if needed (just in case)
        h = h.reshape(ny, nx)
    return h

# Start with zeros
def init_model(h):
    u = np.zeros((ny, nx))
    v = np.zeros((ny, nx))
    z = np.zeros((ny, nx))
    return u, v, z

# Wind for each scenario
def get_wind(t, scen):
    if scen == 1:
        return 10.0, 0.0  # constant east
    elif scen == 2:
        return (10.0, 0.0) if t < 50 else (0.0, 0.0)
    elif scen == 3:
        return (10.0, 5.0) if t < 50 else (0.0, 0.0)  # east + north
    elif scen == 4:
        return (10.0, 5.0) if t < 50 else (0.0, 0.0)
    return 0.0, 0.0

# Add the barrier for scenario 4
def add_barrier(u, v):
    u_b = u.copy()
    v_b = v.copy()
    b_x = 20  # middle
    for y in range(ny):
        u_b[y, b_x] = 0.0
        v_b[y, b_x] = 0.0
        if b_x > 0:
            u_b[y, b_x-1] *= 0.1
            v_b[y, b_x-1] *= 0.1
        if b_x < nx-1:
            u_b[y, b_x+1] *= 0.1
            v_b[y, b_x+1] *= 0.1
    return u_b, v_b

# Calculate derivatives
def ddx(var):
    d = np.zeros_like(var)
    d[:, 1:-1] = (var[:, 2:] - var[:, :-2]) / (2 * dx)
    d[:, 0] = (var[:, 1] - var[:, 0]) / dx
    d[:, -1] = (var[:, -1] - var[:, -2]) / dx
    return d

def ddy(var):
    d = np.zeros_like(var)
    d[1:-1, :] = (var[2:, :] - var[:-2, :]) / (2 * dy)
    d[0, :] = (var[1, :] - var[0, :]) / dy
    d[-1, :] = (var[-1, :] - var[-2, :]) / dy
    return d

# Run one scenario
def run_scen(h, scen):
    u, v, z = init_model(h)
    
    # Save history
    u_hist = np.zeros((t_steps, ny, nx))
    v_hist = np.zeros((t_steps, ny, nx))
    z_hist = np.zeros((t_steps, ny, nx))
    
    for t in range(t_steps):
        wx, wy = get_wind(t, scen)
        w_mag = np.sqrt(wx**2 + wy**2)
        w_u = lam * wx * w_mag
        w_v = lam * wy * w_mag
        
        vel_mag = np.sqrt(u**2 + v**2)
        fric_u = r * u * vel_mag / (h**2 + 1e-6)
        fric_v = r * v * vel_mag / (h**2 + 1e-6)
        
        pres_u = g * h * ddx(z)
        pres_v = g * h * ddy(z)
        
        cori_u = f * v
        cori_v = -f * u
        
        # Update
        du = -pres_u - fric_u + w_u + cori_u
        dv = -pres_v - fric_v + w_v + cori_v
        dz = -ddx(u) - ddy(v)
        
        u_new = u + du * dt
        v_new = v + dv * dt
        z_new = z + dz * dt
        
        # Add barrier if needed
        if scen == 4:
            u_new, v_new = add_barrier(u_new, v_new)
        
        # No flow on land
        land = h == 0
        u_new[land] = 0
        v_new[land] = 0
        z_new[land] = 0
        
        u, v, z = u_new, v_new, z_new
        u_hist[t] = u
        v_hist[t] = v
        z_hist[t] = z
        
        if t % 20 == 0:
            print(f"Scenario {scen}, Time step {t}/{t_steps}")
    
    return u_hist, v_hist, z_hist

# Calculate avg speeds
def avg_vel(u_h, v_h, h, ts):
    res = {}
    for t in ts:
        u = u_h[t] / (h + 1e-6)
        v = v_h[t] / (h + 1e-6)
        water = h > 0
        res[t] = (np.mean(u[water]), np.mean(v[water]))
    return res

# Plot sea level over time
def plot_sea(z_h, x, y, scen):
    x = np.clip(x, 0, nx-1)
    y = np.clip(y, 0, ny-1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(z_h[:, y, x])
    plt.xlabel('Time Step')
    plt.ylabel('Sea Level (m)')
    plt.title(f'Sea Level at [{x}, {y}] - Scen {scen}')
    plt.grid(True)
    plt.savefig(f'figures/sc{scen}_sea_level.png')
    plt.close()

# Plot std dev maps
def plot_std(u_h, v_h, z_h, scen):
    std_z = np.std(z_h, axis=0)
    std_u = np.std(u_h, axis=0)
    std_v = np.std(v_h, axis=0)
    
    plt.figure(figsize=(10, 6))
    plt.imshow(std_z, origin='lower', cmap='viridis')
    plt.colorbar(label='Std Dev (m)')
    plt.title(f'Sea Level Std - Scen {scen}')
    plt.savefig(f'figures/sc{scen}_std_zeta.png')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    plt.imshow(std_u, origin='lower', cmap='viridis')
    plt.colorbar(label='Std Dev (m²/s)')
    plt.title(f'East Std - Scen {scen}')
    plt.savefig(f'figures/sc{scen}_std_u.png')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    plt.imshow(std_v, origin='lower', cmap='viridis')
    plt.colorbar(label='Std Dev (m²/s)')
    plt.title(f'North Std - Scen {scen}')
    plt.savefig(f'figures/sc{scen}_std_v.png')
    plt.close()

# Hovmueller plot
def plot_hovmueller(z_h, y, scen):
    y = np.clip(y, 0, ny-1)
    data = z_h[:, y, :]
    
    plt.figure(figsize=(10, 6))
    plt.imshow(data, aspect='auto', origin='lower', cmap='coolwarm')
    plt.colorbar(label='Sea Level (m)')
    plt.xlabel('x')
    plt.ylabel('Time Step')
    plt.title(f'Hovmueller at y={y} - Scen {scen}')
    plt.savefig(f'figures/hovmueller_sc{scen}.png')
    plt.close()

# Spectral analysis
def plot_spec(z_hists, x, y, scens):
    x = np.clip(x, 0, nx-1)
    y = np.clip(y, 0, ny-1)
    
    plt.figure(figsize=(10, 6))
    for s in scens:
        ts = z_hists[s-1][:, y, x]
        freq, pwr = welch(ts, fs=1/dt)
        plt.semilogx(freq, pwr, label=f'Scen {s}')
    
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power')
    plt.title(f'Spectrum at [{x}, {y}]')
    plt.legend()
    plt.grid(True)
    plt.savefig('figures/spectral_analysis.png')
    plt.close()

# Plot flow at a time step
def plot_flow(u_h, v_h, h, t, scen):
    u = u_h[t] / (h + 1e-6)
    v = v_h[t] / (h + 1e-6)
    land = h == 0
    u[land] = np.nan
    v[land] = np.nan
    
    plt.figure(figsize=(10, 6))
    xg, yg = np.meshgrid(np.arange(nx), np.arange(ny))
    plt.quiver(xg, yg, u, v, scale=5, width=0.002)
    plt.imshow(land, cmap='gray', alpha=0.5, origin='lower')
    plt.title(f'Flow at step {t} - Scen {scen}')
    plt.savefig(f'figures/flow_sc{scen}.png')
    plt.close()

# Eddy kinetic energy
def plot_eke(u_hs, v_hs, h, scens):
    eke_vals = []
    for s in range(len(scens)):
        eke = []
        for t in range(t_steps):
            u = u_hs[s][t] / (h + 1e-6)
            v = v_hs[s][t] / (h + 1e-6)
            water = h > 0
            u_avg = np.mean(u[water])
            v_avg = np.mean(v[water])
            eke_t = 0.5 * np.mean(( (u - u_avg)[water]**2 + (v - v_avg)[water]** 2 ))
            eke.append(eke_t)
        eke_vals.append(np.mean(eke))
    
    plt.figure(figsize=(10, 6))
    plt.bar([f'Scen {s}' for s in scens], eke_vals)
    plt.ylabel('Mean EKE (m²/s²)')
    plt.title('Eddy Kinetic Energy')
    plt.savefig('figures/eddy_kinetic_energy.png')
    plt.close()
    return eke_vals

# Run everything
if __name__ == "__main__":
    # Load bathymetry from data.txt instead of generating
    h = get_bathymetry()
    
    # Plot it
    plt.figure(figsize=(10, 6))
    plt.imshow(h, origin='lower', cmap='Blues_r')
    plt.colorbar(label='Depth (m)')
    plt.title('Lake Bottom (40x20)')
    plt.savefig('figures/topography.png')
    plt.close()
    
    # Run all 4 scenarios
    scens = [1, 2, 3, 4]
    res = []
    
    for s in scens:
        print(f"Running scenario {s}...")
        u, v, z = run_scen(h, s)
        res.append((u, v, z))
        
        # Get avg velocities
        avg_v = avg_vel(u, v, h, [50, 100])
        print(f"Scenario {s} mean velocities:")
        print(f"  Step 50: u = {avg_v[50][0]:.4f} m/s, v = {avg_v[50][1]:.4f} m/s")
        print(f"  Step 100: u = {avg_v[100][0]:.4f} m/s, v = {avg_v[100][1]:.4f} m/s")
        
        # Make plots
        plot_sea(z, 25, 10, s)
        plot_std(u, v, z, s)
        plot_hovmueller(z, 10, s)
        plot_flow(u, v, h, 50, s)
    
    # Get all results
    u_hs = [r[0] for r in res]
    v_hs = [r[1] for r in res]
    z_hs = [r[2] for r in res]
    
    # Do spectral analysis
    plot_spec(z_hs, 25, 10, scens)
    
    # Calculate EKE
    eke = plot_eke(u_hs, v_hs, h, scens)
    print("\nMean Eddy Kinetic Energy:")
    for i, s in enumerate(scens):
        print(f"  Scenario {s}: {eke[i]:.6f} m²/s²")
    
    print("\nAll done.")