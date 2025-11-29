import numpy as np
from scipy.integrate import odeint

class Pendulum:
    """
    Class to generate pendulum data.
    """
    def __init__(self, n_ics=10, t0=0.0, t1=10.0, dt=0.02, z1range=None, z2range=None):
        """Create a Pendulum data generator instance.

        Parameters
        - n_ics: number of initial conditions (trajectories)
        - t0, t1, dt: time range and step
        - z1range: [min,max] for angle initial condition (default [-pi, pi])
        - z2range: [min,max] for angular velocity initial condition (default [-2.1, 2.1])
        """
        self.n_ics = int(n_ics)
        self.t0 = t0
        self.t1 = t1
        self.dt = dt
        self.t = np.arange(self.t0, self.t1, self.dt)
        self.z1range = np.array([-np.pi, np.pi]) if z1range is None else np.array(z1range)
        self.z2range = np.array([-2.1, 2.1]) if z2range is None else np.array(z2range)

    def get_pendulum_data(self):
        """Return a dict containing flattened data arrays for the instance's settings.

        Output dict keys: 't', 'x', 'dx', 'ddx', 'z', 'dz'
        Shapes: x,dx,ddx are flattened over (n_ics * n_time, -1). z and dz store state and state-deriv.
        """
        t, x, dx, ddx, z, dz = self.generate_pendulum_data()
        n_flat = self.n_ics * t.size
        flat_state = z.reshape((n_flat, -1))
        flat_derivative = dz.reshape((n_flat, -1))

        data = {}
        data['t'] = t
        data['x'] = x.reshape((n_flat, -1))
        data['dx'] = dx.reshape((n_flat, -1))
        data['ddx'] = ddx.reshape((n_flat, -1))
        data['state'] = flat_state
        data['state_derivative'] = flat_derivative
        # Backwards compatible one-dimensional angle entry
        data['z'] = flat_state[:, 0:1]
        data['dz'] = flat_derivative[:, 0:1]
        # Sample-level metadata useful for PINNs/SINDy
        tiled_time = np.tile(t, self.n_ics)
        data['sample_time'] = tiled_time.reshape(n_flat, 1)
        data['trajectory_id'] = np.repeat(np.arange(self.n_ics), t.size)
        return data

    def generate_pendulum_data(self):
        """Simulate pendulum trajectories for this instance's initial condition distribution."""
        f = lambda z, t: [z[1], -np.sin(z[0])]
        t = self.t

        z = np.zeros((self.n_ics, t.size, 2))
        dz = np.zeros(z.shape)

        i = 0
        while i < self.n_ics:
            z0 = np.array([
                (self.z1range[1] - self.z1range[0]) * np.random.rand() + self.z1range[0],
                (self.z2range[1] - self.z2range[0]) * np.random.rand() + self.z2range[0],
            ])
            # reject initial conditions outside an energy-like constraint
            if np.abs(z0[1] ** 2 / 2. - np.cos(z0[0])) > 0.99:
                continue
            z[i] = odeint(f, z0, t)
            dz[i] = np.array([f(z[i, j], t[j]) for j in range(len(t))])
            i += 1

        x, dx, ddx = self.pendulum_to_movie(z, dz)

        # n = 51
        # xx,yy = np.meshgrid(np.linspace(-1.5,1.5,n),np.linspace(1.5,-1.5,n))
        # create_image = lambda theta : np.exp(-((xx-np.cos(theta-np.pi/2))**2 + (yy-np.sin(theta-np.pi/2))**2)/.05)
        # argument_derivative = lambda theta,dtheta : -1/.05*(2*(xx - np.cos(theta-np.pi/2))*np.sin(theta-np.pi/2)*dtheta \
        #                                                   + 2*(yy - np.sin(theta-np.pi/2))*(-np.cos(theta-np.pi/2))*dtheta)
        # argument_derivative2 = lambda theta,dtheta,ddtheta : -2/.05*((np.sin(theta-np.pi/2))*np.sin(theta-np.pi/2)*dtheta**2 \
        #                                                            + (xx - np.cos(theta-np.pi/2))*np.cos(theta-np.pi/2)*dtheta**2 \
        #                                                            + (xx - np.cos(theta-np.pi/2))*np.sin(theta-np.pi/2)*ddtheta \
        #                                                            + (-np.cos(theta-np.pi/2))*(-np.cos(theta-np.pi/2))*dtheta**2 \
        #                                                            + (yy - np.sin(theta-np.pi/2))*(np.sin(theta-np.pi/2))*dtheta**2 \
        #                                                            + (yy - np.sin(theta-np.pi/2))*(-np.cos(theta-np.pi/2))*ddtheta)
            
        # x = np.zeros((n_ics, t.size, n, n))
        # dx = np.zeros((n_ics, t.size, n, n))
        # ddx = np.zeros((n_ics, t.size, n, n))
        # for i in range(n_ics):
        #     for j in range(t.size):
        #         z[i,j,0] = wrap_to_pi(z[i,j,0])
        #         x[i,j] = create_image(z[i,j,0])
        #         dx[i,j] = (create_image(z[i,j,0])*argument_derivative(z[i,j,0], dz[i,j,0]))
        #         ddx[i,j] = create_image(z[i,j,0])*((argument_derivative(z[i,j,0], dz[i,j,0]))**2 \
        #                         + argument_derivative2(z[i,j,0], dz[i,j,0], dz[i,j,1]))

        return t, x, dx, ddx, z, dz


    def pendulum_to_movie(self, z, dz):
        n_ics = z.shape[0]
        n_samples = z.shape[1]
        n = 51
        y1, y2 = np.meshgrid(np.linspace(-1.5, 1.5, n), np.linspace(1.5, -1.5, n))
        create_image = lambda theta: np.exp(-((y1 - np.cos(theta - np.pi / 2)) ** 2 + (y2 - np.sin(theta - np.pi / 2)) ** 2) / 0.05)
        argument_derivative = lambda theta, dtheta: -1.0 / 0.05 * (
            2 * (y1 - np.cos(theta - np.pi / 2)) * np.sin(theta - np.pi / 2) * dtheta
            + 2 * (y2 - np.sin(theta - np.pi / 2)) * (-np.cos(theta - np.pi / 2)) * dtheta
        )
        argument_derivative2 = lambda theta, dtheta, ddtheta: -2.0 / 0.05 * (
            (np.sin(theta - np.pi / 2)) * np.sin(theta - np.pi / 2) * dtheta ** 2
            + (y1 - np.cos(theta - np.pi / 2)) * np.cos(theta - np.pi / 2) * dtheta ** 2
            + (y1 - np.cos(theta - np.pi / 2)) * np.sin(theta - np.pi / 2) * ddtheta
            + (-np.cos(theta - np.pi / 2)) * (-np.cos(theta - np.pi / 2)) * dtheta ** 2
            + (y2 - np.sin(theta - np.pi / 2)) * (np.sin(theta - np.pi / 2)) * dtheta ** 2
            + (y2 - np.sin(theta - np.pi / 2)) * (-np.cos(theta - np.pi / 2)) * ddtheta
        )

        x = np.zeros((n_ics, n_samples, n, n))
        dx = np.zeros((n_ics, n_samples, n, n))
        ddx = np.zeros((n_ics, n_samples, n, n))
        for i in range(n_ics):
            for j in range(n_samples):
                z[i, j, 0] = self.wrap_to_pi(z[i, j, 0])
                x[i, j] = create_image(z[i, j, 0])
                dx[i, j] = create_image(z[i, j, 0]) * argument_derivative(z[i, j, 0], dz[i, j, 0])
                ddx[i, j] = create_image(z[i, j, 0]) * (
                    argument_derivative(z[i, j, 0], dz[i, j, 0]) ** 2
                    + argument_derivative2(z[i, j, 0], dz[i, j, 0], dz[i, j, 1])
                )

        return x, dx, ddx


    def wrap_to_pi(self, z):
        z_mod = z % (2 * np.pi)
        subtract_m = (z_mod > np.pi) * (-2 * np.pi)
        return z_mod + subtract_m