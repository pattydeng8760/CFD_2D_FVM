"""Verify segmentation and finite-volume fluxes around a closed image obstacle."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from pre.case import Mesh,read_case
from pre.geometry import image_mask,preview
from solver.launch import solve
from post.fields import collect

ROOT = Path(__file__).resolve().parents[1]


class ImageTests(unittest.TestCase):
    def test_mask(self):
        """Check physical scaling, image orientation, background removal and hole fill."""
        mesh = Mesh(6.,2.,.025,.05)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'cutout.png'
            # Asymmetric upright L. The lower foot is wider than the top.
            alpha = np.zeros((32,32),np.uint8)
            alpha[6:26,6:12] = 255
            alpha[20:26,6:26] = 255
            alpha[11:13,8:10] = 0
            alpha[0,0] = 255
            image = Image.new('RGBA',(32,32),'black')
            image.putalpha(Image.fromarray(alpha))
            image.save(path)
            mask = image_mask(path,mesh,1.)
            self.assertEqual(mask.shape,(240,40))
            self.assertEqual(mask[:,10].sum(),40)
            self.assertEqual(mask[:,29].sum(),12)
            self.assertEqual(mask.sum(),408)
            Image.fromarray(255-alpha).save(path)
            np.testing.assert_array_equal(mask,image_mask(path,mesh,1.,'background'))
            with self.assertRaises(ValueError):
                image_mask(path,mesh,2.,'dark')

    def test_x_start(self):
        """Align the leading cell and the texture while preserving physical height."""
        mesh = Mesh(6.,2.,.025,.05)
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            path = directory/'body.png'
            # A thin protrusion disappears during area averaging, leaving an
            # empty column on the left side of the resampled crop.
            alpha = np.zeros((100,100),np.uint8)
            alpha[:,10:] = 255
            alpha[10,:10] = 255
            picture = Image.new('RGBA',(100,100),'black')
            picture.putalpha(Image.fromarray(alpha))
            picture.save(path)
            original = image_mask(path,mesh,1.)
            start = np.flatnonzero(original.any(axis=1))[0]
            initial = mesh.subject[1]
            moved = image_mask(path,mesh,1.,x_start=1.007)
            self.assertEqual(np.flatnonzero(moved.any(axis=1))[0],40)
            np.testing.assert_array_equal(moved,np.roll(original,40-start,axis=0))
            np.testing.assert_allclose(np.subtract(mesh.subject[1],initial),
                                       [(40-start)*mesh.dx]*2+[0.,0.])
            for value in (True,'1',float('nan'),.01,5.9):
                with self.assertRaisesRegex(ValueError,'x_start'):
                    image_mask(path,mesh,1.,x_start=value)
            text = (ROOT/'tests/step.toml').read_text()
            case = directory/'input.toml'
            case.write_text(text[:text.index('[step]')]+'[image]\nfile = "body.png"\nheight = 0.6\nx_start = 1.5\n'
                            +text[text.index('[fluid]'):])
            _,grid,_ = read_case(case)
            self.assertEqual(np.flatnonzero(grid.solid.any(axis=1))[0],15)

    def run_channel(self,ranks,transient=False):
        """
        Project a masked flow on a serial or 2 x 2 MPI grid.

        Parameters:
        -----------
        ranks : int
            One or four processes. The obstacle crosses both interfaces.
        transient : bool
            Use two implicit physical steps when enabled.

        Returns:
        --------
        dict of cell fields (60,20) and staggered face mass flows.
        """
        # Use the fixed test channel so personal edits to image.toml cannot
        # alter the obstacle dimensions, decomposition or convergence settings.
        text = (ROOT/'tests/step.toml').read_text()
        text = text[:text.index('[step]')]+('[image]\nfile = "body.png"\nheight = 0.8\n\n')+text[text.index('[fluid]'):]
        text = text.replace('length_x = 8.0','length_x = 6.0').replace('length_y = 1.0','length_y = 2.0')
        text = text.replace('dynamic_viscosity = 0.01','dynamic_viscosity = 0.05')
        if ranks==1:
            text = text.replace('ranks = 4','ranks = 1').replace('blocks_x = 2','blocks_x = 1')
            text = text.replace('blocks_y = 2','blocks_y = 1')
        elif not transient:
            text = text.replace('"jacobi"','"multigrid"').replace('[numerics]','[numerics]\ncoarse_iterations = 15')
        if transient:
            controls = (ROOT/'transient.toml').read_text().split('[time]')[1]
            text = text.replace('coupling = "simple"','coupling = "piso"')
            # A loose PCG norm alone can leave a local continuity violation.
            text = text.replace('pressure_tolerance = 1e-9','pressure_tolerance = 0.05')
            text = text.replace('"jacobi"','"multigrid"')
            text += '[time]'+controls.replace('steps = 10','steps = 2').replace('save_interval = 5','save_interval = 2')
        with tempfile.TemporaryDirectory() as work,contextlib.redirect_stdout(io.StringIO()):
            folder = Path(work)
            path = folder/'case.toml'
            path.write_text(text)
            # Cut two corners to expose walls in all four coordinate directions.
            alpha = np.zeros((12,12),np.uint8)
            alpha[2:10,2:10] = 255
            alpha[2:4,2:4] = alpha[8:10,8:10] = 0
            image = Image.new('RGBA',(12,12),(242,15,190,255))
            image.putalpha(Image.fromarray(alpha))
            image.save(folder/'body.png')
            case,m,args = read_case(path)
            preview(m,folder)
            self.assertTrue(solve(case,args,folder))
            data = collect(folder,m,ranks,case['fluid']['density'],case)
            self.assertEqual(data['solid'].sum(),56)
            self.assertLess(abs(data['divergence']).max(),1e-8)
            np.testing.assert_allclose(data['fx'].sum(axis=1),2.,rtol=0,atol=1e-9)
            if transient:
                # A distinct foreground color should survive every local GIF palette.
                from post.animation import animate
                from post.fields import export,plot
                export(folder,m,data)
                case['time'].update(steps=1,save_interval=1)
                plot(folder,m,data,case,True)
                animate(folder,m,case)
                for name in ('u','v','umag','pressure','vectors','streamlines'):
                    self.check_subject(folder/f'{name}.png')
                for name in ('velocity','streamlines','pressure'):
                    self.check_subject(folder/'animations'/f'{name}.gif')
            return data

    def check_subject(self,path):
        """Verify that a magenta cutout stays centered and the full channel remains visible."""
        with Image.open(path) as photo:
            rgb = np.asarray(photo.convert('RGB'))
            focus = np.all(rgb==[242,15,190],axis=2)
            self.assertTrue(focus.any(),path.name)
            y,x = np.where(focus)
            self.assertLess(np.ptp(x)/photo.width,.17)
            self.assertGreater(np.ptp(x)/photo.width,.06)
            self.assertAlmostEqual(x.mean()/photo.width,.5,delta=.1)

    def test_open_faces(self):
        """Audit all solid faces and compare serial Jacobi against distributed multigrid."""
        serial = self.run_channel(1)
        parallel = self.run_channel(4)
        for key in ('u','v','pressure','fx','fy'):
            np.testing.assert_allclose(parallel[key],serial[key],rtol=0,atol=1e-8)

    def test_unsteady(self):
        """Check inlet, outlet and zero penetration after transient pressure projection."""
        self.run_channel(4,True)
