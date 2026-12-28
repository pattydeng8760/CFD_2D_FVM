"""Wall shear, impermeability and partition checks for the shared FV operators."""
from pathlib import Path
import contextlib
import io
import tempfile
import unittest
import numpy as np
from pre.case import read_case
from solver.launch import solve
from post.fields import collect

ROOT = Path(__file__).resolve().parents[1]


class SlipTests(unittest.TestCase):
    def run_lid(self,wall,ranks=1):
        """
        Start a small viscous cavity with one moving north face.

        Parameters:
        -----------
        wall : str
            North TOML entries. Other faces are stationary free-slip walls.
        ranks : int
            Number of x blocks.

        Returns:
        --------
        dict of corrected fields with (16,16) cells and staggered mass flows.
        """
        text = (ROOT/'transient.toml').read_text()
        text = text[:text.index('[boundary.west]')]+'''[boundary.west]
type = "slip"
[boundary.east]
type = "slip"
[boundary.south]
type = "slip"
[boundary.north]
'''+wall+'\n'+text[text.index('[numerics]'):]
        text = text.replace('ranks = 4',f'ranks = {ranks}')
        text = text.replace('blocks_x = 2',f'blocks_x = {ranks}').replace('blocks_y = 2','blocks_y = 1')
        text = text.replace('steps = 10','steps = 1').replace('save_interval = 5','save_interval = 1')
        with tempfile.TemporaryDirectory() as work,contextlib.redirect_stdout(io.StringIO()):
            directory = Path(work)
            path = directory/'test.toml'
            path.write_text(text)
            case,m,args = read_case(path)
            self.assertTrue(solve(case,args,directory))
            result = collect(directory,m,ranks,case['fluid']['density'],case)
            self.assertLess(abs(result['divergence']).max(),1e-8)
            return result

    def test_damped_lid(self):
        """A finite slip length weakens the forcing. A stress-free lid cannot drive flow."""
        full = self.run_lid('type = "wall"\nu = 2.0')
        partial = self.run_lid('type = "wall"\nu = 2.0\nslip_length = 0.03125')
        parallel = self.run_lid('type = "wall"\nu = 2.0\nslip_length = 0.03125',2)
        quiet = self.run_lid('type = "slip"')
        self.assertGreater(full['u'].max(),partial['u'].max())
        self.assertGreater(partial['u'].max(),0.)
        self.assertEqual(abs(quiet['u']).max()+abs(quiet['v']).max(),0.)
        for key in ('u','v','fx','fy'):
            np.testing.assert_allclose(partial[key],parallel[key],atol=1e-11,rtol=0.)

    def test_invalid_wall(self):
        """Reject negative slip lengths, incompatible speeds and normal components."""
        for wall in ('type = "wall"\nu = 0.0\nslip_length = -0.1',
                     'type = "slip"\nu = 1.0','type = "slip"\nv = 0.0'):
            with self.subTest(wall=wall),self.assertRaisesRegex(ValueError,'slip'):
                self.run_lid(wall)

    def test_step(self):
        """A free-slip channel top and bottom preserve zero leakage through the step."""
        text = (ROOT/'tests/step.toml').read_text().replace('type = "wall"','type = "slip"')
        text = text.replace('ranks = 4','ranks = 1').replace('blocks_x = 2','blocks_x = 1')
        text = text.replace('blocks_y = 2','blocks_y = 1').replace('coupling = "simple"','coupling = "simplec"')
        with tempfile.TemporaryDirectory() as work,contextlib.redirect_stdout(io.StringIO()):
            directory = Path(work)
            path = directory/'case.toml'
            path.write_text(text)
            case,m,args = read_case(path)
            self.assertTrue(solve(case,args,directory))
            fields = collect(directory,m,1,case['fluid']['density'],case)
            np.testing.assert_allclose(fields['fx'].sum(axis=1),.5,atol=1e-9,rtol=0.)
            self.assertGreater(fields['u'][0,-1],.9)
