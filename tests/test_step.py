"""Physical and decomposition checks for the backward-facing step."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pre.case import read_case
from solver.launch import solve
from post.fields import collect

ROOT = Path(__file__).resolve().parents[1]


class StepTests(unittest.TestCase):
    def simulate(self,bx,by,pressure=0.,transient=False,accelerate=False):
        """
        Solve the open channel with the specified MPI layout and pressure datum.

        Parameters:
        -----------
        bx, by : int
            Number of process blocks along each Cartesian axis.
        pressure : float
            Prescribed outlet face pressure [Pa].
        transient : bool
            Advance two implicit PISO steps when true.

        accelerate : bool
            Use SIMPLEC, multigrid, pseudo-time, variable pressure accuracy and coarse startup.

        Returns:
        --------
        dict of cell data (80,12 for steady cases and 80,10) and integrated face flows per metre of depth.
        """
        text = (ROOT/'tests/step.toml').read_text()
        text = text.replace('ranks = 4',f'ranks = {bx*by}')
        text = text.replace('blocks_x = 2',f'blocks_x = {bx}').replace('blocks_y = 2',f'blocks_y = {by}')
        text = text.replace('pressure = 0.0',f'pressure = {pressure}')
        if not transient:
            text = text.replace('dy = 0.1','dy = 0.08333333333333333')
        if accelerate:
            text = text.replace('coupling = "simple"','coupling = "simplec"')
            text = text.replace('"jacobi"','"multigrid"').replace('[numerics]',
                        '[numerics]\nadaptive_pressure = true\npseudo_cfl = 2.0\ncoarse_iterations = 40')
        if transient:
            controls = (ROOT/'transient.toml').read_text().split('[time]')[1]
            text = text.replace('coupling = "simple"','coupling = "piso"')
            text += '[time]'+controls.replace('steps = 10','steps = 2').replace('save_interval = 5','save_interval = 2')

        with tempfile.TemporaryDirectory() as work,contextlib.redirect_stdout(io.StringIO()):
            folder = Path(work)
            path = folder/'case.toml'
            path.write_text(text)
            case,m,args = read_case(path)
            self.assertTrue(solve(case,args,folder))
            if accelerate:
                # Verify the final sweep uses the raw steady mobility and that
                # the entire run satisfied the per-cell mass budget.
                rows = np.genfromtxt(folder/'history.csv',names=True,delimiter=',',ndmin=1)
                self.assertTrue((folder/'coarse_history.csv').is_file())
                self.assertGreater(rows['pseudo_cfl'][0],0.)
                self.assertEqual(rows['pseudo_cfl'][-1],0.)
                self.assertLess(rows['pressure_target'][-1],rows['pressure_target'][0])
                self.assertLess(rows['corrected_div'].max(),case['numerics']['tolerance'])
            fields = collect(folder,m,bx*by,case['fluid']['density'],case)

        # Audit every cross-section, including the step edge and the pressure exit.
        np.testing.assert_allclose(fields['fx'].sum(axis=1),.5,atol=1e-10,rtol=0)
        self.assertLess(abs(fields['divergence']).max(),1e-9)
        self.assertEqual(fields['solid'].sum(),100 if transient else 120)
        return fields

    def test_acceleration(self):
        """Check the final physical solution against a fixed-tolerance Jacobi solve."""
        reference = self.simulate(1,1)
        result = self.simulate(2,1,accelerate=True)
        for key in ('u','v','pressure'):
            np.testing.assert_allclose(result[key],reference[key],atol=2e-6,rtol=0)

    def test_step(self):
        """Verify recirculation, outlet pressure shift and a split across the riser."""
        serial = self.simulate(1,1)
        parallel = self.simulate(3,2,7.)
        self.assertLess(serial['u'][20:30,0].min(),-.01)
        self.assertGreater(serial['u'][-1,0],0.)
        for key in ('u','v','fx','fy'):
            np.testing.assert_allclose(parallel[key],serial[key],atol=1e-9,rtol=0)
        np.testing.assert_allclose(parallel['pressure'],serial['pressure']+7.,atol=1e-8,rtol=0)

    def test_projection(self):
        """Check the physical-time outlet correction across four MPI blocks."""
        self.simulate(2,2,transient=True)

    def test_alignment(self):
        """Reject a riser cutting through a column of Cartesian cells."""
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'case.toml'
            path.write_text((ROOT/'tests/step.toml').read_text().replace('length = 2.0','length = 2.04'))
            with self.assertRaises(ValueError):
                read_case(path)
