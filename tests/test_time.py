"""Transient verification using the same MPI binary as the production runner."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pre.case import CONVECTION,read_case,time_controls
from solver.launch import solve
from post.fields import collect

ROOT = Path(__file__).resolve().parents[1]


class TimeTests(unittest.TestCase):
    def simulate(self,method,steps,ranks=1,scheme="central",blocks_y=1):
        """
        Advance the rectangular startup with a fixed final time of 0.08 s.

        Parameters:
        -----------
        method, steps, ranks : str, int, int
            Integration formula, physical advances and MPI workers.

        Returns:
        --------
        ndarray (2, 8, 6), corrected velocity components in m/s.
        """
        case,m,args = read_case(ROOT/'transient.toml')
        case['compute'].update(ranks=ranks,blocks_x=ranks//blocks_y,blocks_y=blocks_y)
        case['time'].update(method=method,steps=steps,dt=.08/steps,inner_tolerance=1e-12,
                            save_interval=steps,max_outer=60)
        case['fluid'].update(density=2.,dynamic_viscosity=.2)
        case['boundary']['north']['u']=1.
        m=type(m)(1.,1.,1/8,1/6)
        args[:13]=[8,6,ranks//blocks_y,blocks_y,m.dx,m.dy,2.,.2,0.,0.,0.,0.,1.]
        case['numerics']['convection']=scheme
        args[21]=CONVECTION.index(scheme)
        args[23:]=time_controls(case,m)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            directory=Path(folder)
            self.assertTrue(solve(case,args,directory))
            data=collect(directory,m,ranks,2.)
            self.assertLess(abs(data['divergence']).max(),1e-9)
            return np.stack([data['u'],data['v']])

    def test_convection(self):
        """Compare both velocity fields (2,8,6) across thin and uneven MPI blocks."""
        solutions=[]
        for scheme in CONVECTION[2:]:
            with self.subTest(scheme=scheme):
                serial=self.simulate('backward_euler',8,scheme=scheme)
                parallel=self.simulate('backward_euler',8,8,scheme,4)
                np.testing.assert_allclose(serial,parallel,atol=1e-10,rtol=0.)
                for other in solutions:
                    self.assertGreater(abs(serial-other).max(),1e-9)
                solutions.append(serial)

    def test_methods(self):
        """
        Measure temporal self-convergence and invariance under domain subdivision.

        Parameters:
        -----------
        None. Compare three grids in time at identical physical resolution.

        Returns:
        --------
        None. Check all five temporal orders and two-rank equivalent solutions.
        """
        for method in ('forward_euler','backward_euler','rk2','ab2','crank_nicolson'):
            with self.subTest(method=method):
                a,b,c = [self.simulate(method,n) for n in (16,32,64)]
                order = np.log2(np.linalg.norm(a-b)/np.linalg.norm(b-c))
                print(method,order)
                self.assertAlmostEqual(order,1 if 'euler' in method else 2,delta=.2)
                np.testing.assert_allclose(self.simulate(method,16,2),a,atol=1e-10,rtol=0)

    def test_cfl(self):
        """
        Check lid and explicit viscous budgets before the native program launches.

        Parameters:
        -----------
        None. Load the rectangular case and override physical time in memory.

        Returns:
        --------
        None. Verify both explicit and implicit limits.
        """
        case,m,args = read_case(ROOT/'transient.toml')
        for method in ('forward_euler','rk2','ab2','backward_euler','crank_nicolson'):
            case['time'].update(method=method,dt=1.e4)
            with self.assertRaisesRegex(ValueError,'CFL'):
                time_controls(case,m)

    def test_dump(self):
        """
        Check run logging, temporary block cleanup and physical output times.

        Parameters:
        -----------
        None. Run a short four-rank case in a unique folder.

        Returns:
        --------
        None. Verify all frames, physical times and plotted residuals.
        """
        import xml.etree.ElementTree as ET
        from run.__main__ import Simulation
        with tempfile.TemporaryDirectory() as work,contextlib.redirect_stdout(io.StringIO()) as terminal:
            path=Path(work)/'test.toml'
            template=(ROOT/'transient.toml').read_text()
            path.write_text(template.replace('directory = "results/transient"',f'directory = "{work}/run"'))
            runner=Simulation(path)
            runner.main()
            folder=runner.directory
            self.assertFalse(list(folder.rglob('block_*.bin')))
            self.assertTrue((folder/'residuals.png').read_bytes().startswith(b'\x89PNG'))
            self.assertEqual(terminal.getvalue(),(folder/'run.log').read_text())
            # Check the streamed files decode and preserve physical output cadence.
            from PIL import Image
            for name in ('velocity','pressure','streamlines'):
                with Image.open(folder/'animations'/f'{name}.gif') as video:
                    self.assertEqual(video.n_frames,2)
                    self.assertEqual(video.info['duration'],50)
                    self.assertEqual(video.info['loop'],0)
                    video.seek(1)
                    video.load()
            self.assertIn('Local time',terminal.getvalue())
            self.assertIn('Total run wall time',terminal.getvalue())
            self.assertNotIn('Continuity after',terminal.getvalue())
            times=ET.parse(folder/'flow.pvd').findall('Collection/DataSet')
            np.testing.assert_allclose([float(t.get('timestep')) for t in times],[.025,.05])
            for frame in times:
                ET.parse(folder/frame.get('file'))

    def test_simplec(self):
        """
        Compare the converged pressure and velocity with both correction formulas.

        Parameters:
        -----------
        None. Steady Re 100 on a 16 by 16 grid distributed over four ranks.

        Returns:
        --------
        None. Require matching steady solutions to the outer tolerance.
        """
        with tempfile.TemporaryDirectory() as work,contextlib.redirect_stdout(io.StringIO()):
            path=Path(work)/'input.toml'
            template=(ROOT/'transient.toml').read_text().replace('u = 2.0','u = 1.0')
            for coupling in ['simple','simplec','multigrid']:
                if coupling=='multigrid':
                    template = template.replace('"cosine"','"multigrid"')
                    template = template.replace('coupling = "piso"','coupling = "simple"')
                path.write_text(template.replace('coupling = "piso"',f'coupling = "{coupling}"'))
                case,m,args=read_case(path)
                self.assertTrue(solve(case,args,Path(work)))
                fields=collect(Path(work),m,4,1.)
                if coupling=='simple':
                    reference=fields
                else:
                    for key in ('u','v','pressure'):
                        np.testing.assert_allclose(fields[key],reference[key],atol=2e-6,rtol=0)
