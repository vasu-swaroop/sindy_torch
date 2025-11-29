from scipy.integrate import odeint
import numpy as np
from schemas import EquationParams


class SimulateOde():

    def __init__(self, EquationParams: EquationParams):
        self.equation = EquationParams.equation
        self.functions = EquationParams.functions
        self.activation_matrix = EquationParams.activation_matrix
        self.num_vars = EquationParams.num_vars
        self.model = self._build_model()

    def _build_model(self):
        """
        Build the ODE model based on the provided equation parameters.
        """
        def model(y, t):
            dydt = []
            for i in range(self.num_vars):
                expr = self.equation
                for j in range(self.num_vars):
                    expr = expr.replace(f'x{j+1}', f'y[{j}]')
                for k, func in enumerate(self.functions):
                    if self.activation_matrix[i][k]:
                        expr = expr.replace(f'f{k+1}()', f'{func}(t)')
                    else:
                        expr = expr.replace(f'f{k+1}()', '0')
                dydt.append(eval(expr))
            return dydt
        return model
    
    def parse_equation_str(self, equation_str):
        """
        Parse the equation string to create the EquationParams object.
        Reads the equation string and extracts the necessary components.
        Returns an EquationParams instance.

        """ 

    
    def simulate(self, x0, t):
            """
            Simulate the ODE system defined in the model instance.

            Parameters:
            x0 : array_like
                Initial conditions for the state variables.
            t : array_like
                Time points where the solution is computed.

            Returns:
            ndarray
                Simulated state variables at each time point.
            """
            def ode_system(x, t):
                return self.model.deriv(x, t)

            x_t = odeint(ode_system, x0, t)
            return x_t    