"""Small end-to-end MPI checks using the actual native executable."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pre.case import Mesh,read_case
from solver.launch import solve
from post.fields import collect

ROOT = Path(__file__).resolve().parents[1]


class PartitionTests(unittest.TestCase):
    def test_invalid_spacing(self):
        """
        Exercise nonintegral spacing and a vanishing mesh size.

        Parameters:
        -----------
        None. Uses a two-metre rectangle.

        Returns:
        --------
        None. Requires both invalid grids to raise ValueError.
        """
        for dx in (.3,0.):
            with self.assertRaises(ValueError):
                Mesh(2.,1.,dx,.1)

    def test_partition(self):
        """
        Compare serial and decomposed solutions with unequal dx and dy.

        Parameters:
        -----------
        None. Use an 11 by 7 mesh with four different wall speeds.

        Returns:
        --------
        None. Check shared interfaces, fields and corrected divergence.
        """
        # Use a fixed physical case independent of changes to the editable runner.
        import re
        original = (ROOT/'cavity.toml').read_text()
        for ranks,bx,by,method in [(1,1,1,'jacobi'),(1,1,1,'cosine'),
                                   (6,3,2,'cosine'),(18,6,3,'cosine')]:
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                path = directory/'input.toml'
                values = dict(length_x=2.2,length_y=.7,dx=.2,dy=.1,density=1.,dynamic_viscosity=.1,
                              pressure=0.,ranks=ranks,blocks_x=bx,blocks_y=by,pressure_iterations=500,
                              pressure_tolerance=1e-9,pressure_preconditioner=method,max_iterations=1000,
                              momentum_sweeps=10,tolerance=1e-6,velocity_relaxation=.7,pressure_relaxation=.3,
                              convection='upwind',coupling='simple')
                template = original
                for key,value in values.items():
                    template = re.sub(rf'^{key}\s*=.*$',f'{key} = {value!r}',template,flags=re.M)
                for side,component,speed in zip(('west','east','south','north'),'vvuu',(.1,-.2,-.1,1.)):
                    template = re.sub(rf'(\[boundary\.{side}\][^[]*?{component} = ).*',
                                      rf'\g<1>{speed}',template)
                path.write_text(template)
                case,m,args = read_case(path)
                self.assertEqual((m.nx,m.ny),(11,7))
                self.assertTrue(solve(case,args,directory))
                fields = collect(directory,m,ranks,1.)
                self.assertLess(abs(fields['divergence']).max(),1e-10)
                if method == 'jacobi':
                    reference = fields
                else:
                    for key in ('u','v','pressure','fx','fy'):
                        np.testing.assert_allclose(fields[key],reference[key],atol=1e-11,rtol=0)
