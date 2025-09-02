import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
def calculate_stream_function(u, v, dx, dy):
    psi = np.zeros_like(u)
    for i in range(1, u.shape[1]):
        psi[0, i] = psi[0, i-1] - v[0, i-1] * dx
    for i in range(u.shape[1]):
        for j in range(1, u.shape[0]):
            psi[j, i] = psi[j-1, i] + u[j-1, i] * dy        
    return psi
def calculate_vorticity(u, v, dx, dy):
    duy = np.zeros_like(u)
    dvx = np.zeros_like(v)
    duy[1:-1, 1:-1] = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2*dy)
    dvx[1:-1, 1:-1] = (v[1:-1, 2:] - v[1:-1, :-2]) / (2*dx)
    duy[0, :] = (u[1, :] - u[0, :]) / dy
    duy[-1, :] = (u[-1, :] - u[-2, :]) / dy
    dvx[:, 0] = (v[:, 1] - v[:, 0]) / dx
    dvx[:, -1] = (v[:, -1] - v[:, -2]) / dx
    return dvx - duy
def simulate_cavity_flow(Re, N_POINTS):
    DOMAIN_SIZE = 1.0
    HORIZONTAL_VELOCITY_TOP = 1.0
    DENSITY = 1.0
    KINEMATIC_VISCOSITY = (HORIZONTAL_VELOCITY_TOP * DOMAIN_SIZE) / Re
    TIME_STEP_LENGTH = min(0.001, 1.0/(4*Re))
    N_ITERATIONS = max(2000, int(Re * 4))
    N_PRESSURE_POISSON_ITERATIONS = 50
    element_length = DOMAIN_SIZE / (N_POINTS - 1)
    x = np.linspace(0.0, DOMAIN_SIZE, N_POINTS)
    y = np.linspace(0.0, DOMAIN_SIZE, N_POINTS)
    X, Y = np.meshgrid(x, y)
    u_old = np.zeros_like(X)
    vold = np.zeros_like(X)
    p_old = np.zeros_like(X)
    u_old[int(0.1*N_POINTS):int(0.2*N_POINTS), int(0.1*N_POINTS):int(0.2*N_POINTS)] = 0.15
    u_old[int(0.8*N_POINTS):int(0.9*N_POINTS), int(0.1*N_POINTS):int(0.2*N_POINTS)] = -0.15
    u_old[int(0.8*N_POINTS):int(0.9*N_POINTS), int(0.8*N_POINTS):int(0.9*N_POINTS)] = 0.15
    def central_difference_x(f):
        diff = np.zeros_like(f)
        diff[1:-1, 1:-1] = (f[1:-1, 2:] - f[1:-1, :-2]) / (2 * element_length)
        return diff
    def central_difference_y(f):
        diff = np.zeros_like(f)
        diff[1:-1, 1:-1] = (f[2:, 1:-1] - f[:-2, 1:-1]) / (2 * element_length)
        return diff
    def laplace(f):
        diff = np.zeros_like(f)
        diff[1:-1, 1:-1] = (
            f[1:-1, :-2] + f[:-2, 1:-1] - 4 * f[1:-1, 1:-1] + f[1:-1, 2:] + f[2:, 1:-1]
        ) / (element_length ** 2)
        return diff
    print(f"Simulating Re = {Re} with {N_POINTS}x{N_POINTS} grid...")
    for _ in tqdm(range(N_ITERATIONS)):
        d_u_prev__d_x = central_difference_x(u_old)
        d_u_prev__d_y = central_difference_y(u_old)
        d_v_prev__d_x = central_difference_x(vold)
        d_v_prev__d_y = central_difference_y(vold)
        laplace__u_prev = laplace(u_old)
        laplace__v_prev = laplace(vold)
        u_t = u_old + TIME_STEP_LENGTH * (
            -(u_old * d_u_prev__d_x + vold * d_u_prev__d_y) + 
            KINEMATIC_VISCOSITY * laplace__u_prev
        )
        v_t = vold + TIME_STEP_LENGTH * (
            -(u_old * d_v_prev__d_x + vold * d_v_prev__d_y) + 
            KINEMATIC_VISCOSITY * laplace__v_prev
        )
        u_t[0, :] = 0.0
        u_t[:, 0] = 0.0
        u_t[:, -1] = 0.0
        u_t[-1, :] = HORIZONTAL_VELOCITY_TOP
        v_t[0, :] = 0.0
        v_t[:, 0] = 0.0
        v_t[:, -1] = 0.0
        v_t[-1, :] = 0.0
        d_u_tent__d_x = central_difference_x(u_t)
        d_v_tent__d_y = central_difference_y(v_t)
        rhs = DENSITY / TIME_STEP_LENGTH * (d_u_tent__d_x + d_v_tent__d_y)
        p_next = np.copy(p_old)
        for _ in range(N_PRESSURE_POISSON_ITERATIONS):
            p_next[1:-1, 1:-1] = (
                p_old[1:-1, :-2] + p_old[:-2, 1:-1] + 
                p_old[1:-1, 2:] + p_old[2:, 1:-1] - 
                element_length**2 * rhs[1:-1, 1:-1]
            ) / 4
            p_next[:, -1] = p_next[:, -2]
            p_next[0, :] = p_next[1, :]
            p_next[:, 0] = p_next[:, 1]
            p_next[-1, :] = p_next[-2, :]
            p_old[:] = p_next.copy()
        dp_next = central_difference_x(p_next)
        d_p_next__d_y = central_difference_y(p_next)
        u_updated = u_t - TIME_STEP_LENGTH / DENSITY * dp_next
        v_updated = v_t - TIME_STEP_LENGTH / DENSITY * d_p_next__d_y
        u_updated[0, :] = 0.0
        u_updated[:, 0] = 0.0
        u_updated[:, -1] = 0.0
        u_updated[-1, :] = HORIZONTAL_VELOCITY_TOP
        v_updated[0, :] = 0.0
        v_updated[:, 0] = 0.0
        v_updated[:, -1] = 0.0
        v_updated[-1, :] = 0.0
        u_old[:] ,vold[:], p_old[:]   =(u_updated.copy(),v_updated.copy(),p_old.copy())
    return u_old ,vold ,DOMAIN_SIZE 
Reynolds_numbers = [100, 400, 1000, 3200]
grid_sizes = {100: 129, 400: 129, 1000: 129, 3200: 257}
for Re in Reynolds_numbers:
    N_POINTS = grid_sizes[Re]
    u, v, domain_size = simulate_cavity_flow(Re, N_POINTS)
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.streamplot(np.linspace(0, domain_size, N_POINTS), np.linspace(0, domain_size, N_POINTS), u, v, color=np.sqrt(u**2 + v**2), linewidth=1, cmap='coolwarm')
    plt.title(f'Streamlines for Re = {Re}, Grid = {N_POINTS}x{N_POINTS}')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.subplot(2, 2, 2)
    plt.contourf(np.linspace(0, domain_size, N_POINTS), np.linspace(0, domain_size, N_POINTS), u, 50, cmap='coolwarm')
    plt.colorbar(label='u-velocity')
    plt.title(f'u-velocity for Re = {Re}, Grid = {N_POINTS}x{N_POINTS}')
    plt.subplot(2, 2, 3)
    plt.contourf(np.linspace(0, domain_size, N_POINTS), np.linspace(0, domain_size, N_POINTS), v, 50, cmap='coolwarm')
    plt.colorbar(label='v-velocity')
    plt.title(f'v-velocity for Re = {Re}, Grid = {N_POINTS}x{N_POINTS}')
    plt.subplot(2, 2, 4)
    plt.quiver(np.linspace(0, domain_size, N_POINTS), np.linspace(0, domain_size, N_POINTS), u, v)
    plt.title(f'Velocity field for Re = {Re}, Grid = {N_POINTS}x{N_POINTS}')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.tight_layout()
    plt.show()