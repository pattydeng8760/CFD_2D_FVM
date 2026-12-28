"""Serial case management around a distributed native solver."""
from datetime import datetime
from pathlib import Path
import argparse
import time
import numpy as np
from pre.case import read_case
from solver.launch import solve
from post.benchmark import compare_cavity
from post.fields import plot
from post.history import assemble_outputs, plot_residuals
from contextlib import redirect_stdout
import sys


class Tee:
    """Line-buffered terminal and run log for the serial case manager."""

    def __init__(self,stream):
        """Keep the current console and one open text log as destinations."""
        self.targets = sys.stdout,stream

    def write(self,message):
        """Forward a string to both streams and return the character count."""
        for target in self.targets:
            target.write(message)
        return len(message)

    def flush(self):
        """Make both copies of the current message visible."""
        for target in self.targets:
            target.flush()


class Simulation:
    """Coordinate preprocessing, distributed solution and case output."""

    def __init__(self, path):
        """
        Assign one physical case to the workflow.

        Parameters:
        -----------
        path : str or Path
            Editable TOML file.

        Returns:
        --------
        None. Stores the input path.
        """
        self.path = Path(path).resolve()

    def pre_process(self):
        """
        Generate cell geometry and prepare a separate case output directory.

        Parameters:
        -----------
        self.path : Path
            Input case file.

        Returns:
        --------
        None. Sets case, mesh, native arguments and output directory.
        """
        self.case,self.mesh,self.args = read_case(self.path)
        settings = self.case['compute']
        self.directory = Path(self.case['output']['directory'])/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.directory.mkdir(parents=True)
        (self.directory/'case.toml').write_bytes(self.path.read_bytes())
        if 'image' in self.case:
            from pre.geometry import preview
            preview(self.mesh,self.directory)
        self.transient = self.case['numerics']['coupling']=='piso'

    def log_settings(self):
        """
        Print physical settings and derived geometry before launching workers.

        Parameters:
        -----------
        self.case : dict
            Validated TOML sections and effective solver defaults.

        Returns:
        --------
        None. Sends the formatted case summary to both streams.
        """
        print(' CFD_2D_FVM | Input settings '.center(100,'='))
        for section,options in self.case.items():
            if section=='time' and not self.transient:
                continue
            print(f'\n----> [{section}]')
            for key,value in options.items():
                if isinstance(value,dict):
                    print(f'    {key}')
                    for name,setting in value.items():
                        print(f'        {name:24} = {setting}')
                else:
                    print(f'    {key:28} = {value}')
        print('\n'+' Mesh preparation and MPI partition '.center(100,'='))
        print(f'    Grid                         = {self.mesh.nx} × {self.mesh.ny}')
        print(f'    Grid spacing [m]             = {self.mesh.dx:g} × {self.mesh.dy:g}')
        fluid = self.case['fluid']
        walls = self.case['boundary']
        speed = max(abs(w.get('u',w.get('v',0.))) for w in walls.values())
        if 'image' in self.case:
            span = np.count_nonzero(self.mesh.solid.any(axis=0))*self.mesh.dy
            x_start = np.flatnonzero(self.mesh.solid.any(axis=1))[0]*self.mesh.dx
            print(f'    First solid face [m]         = {x_start:g}')
            print(f'    Solid cells                  = {self.mesh.solid.sum()}')
            print(f"    Re based on projected height = {fluid['density']*speed*span/fluid['dynamic_viscosity']:g}")
            print(f'    Blockage                     = {span/self.mesh.length_y:.2%}')
            print(f'    Geometry preview             = {self.directory/"geometry.png"}')
        elif 'step' in self.case:
            height = self.case['step']['height']
            inlet = self.mesh.length_y-height
            print(f"    Re based on step height      = {fluid['density']*speed*height/fluid['dynamic_viscosity']:g}")
            print(f"    Area expansion ratio         = {self.mesh.length_y/inlet:g}")
            print(f"    Inlet flux [kg/(m s)]        = {fluid['density']*speed*inlet:g}")
        else:
            print(f"    Re based on width and Umax   = {fluid['density']*speed*self.mesh.length_x/fluid['dynamic_viscosity']:g}")
        print(f'    Global cells                 = {self.mesh.nx*self.mesh.ny}')
        print(f'    Output                       = {self.directory.resolve()}')
        print('\n'+' Distributed finite-volume solve '.center(100,'='),flush=True)

    def run_solver(self):
        """
        Launch the native MPI workers from the serial Python process.

        Parameters:
        -----------
        self.args : list of 22 case scalars

        Returns:
        --------
        None. Stores the global convergence flag.
        """
        start = time.perf_counter()
        self.converged = solve(self.case,self.args,self.directory)
        if 'image' in self.case:
            (self.directory/'solid.bin').unlink()  # The field archive retains the exact mask.
        print('----> MPI elapsed time including launch and final dump = %.3f s' % (time.perf_counter()-start))

    def post_process(self):
        """
        Check cell ownership and conservation and write visualization files.

        Parameters:
        -----------
        self.directory : Path
            Folder with all final rank files.

        Returns:
        --------
        dict with global (nx, ny) cell fields and oriented face mass flows.
        """
        print('\n'+' Field reconstruction and post-processing '.center(100,'='))
        fields = assemble_outputs(self.directory,self.mesh,self.case)
        if self.converged and not self.transient and 'step' not in self.case and 'image' not in self.case:
            compare_cavity(self.directory,self.mesh,fields,self.case)
        if self.case['output']['plots']:
            plot(self.directory,self.mesh,fields,self.case,self.converged)
            plot_residuals(self.directory,self.transient)
            print('----> Saved partitions.png and residuals.png')
            print('----> Saved u.png, v.png, pressure.png, umag.png, vectors.png and streamlines.png.')

        if self.transient and self.case['output']['gif']:
            from post.animation import animate
            animate(self.directory,self.mesh,self.case)

        # Partition graphics use the header of each final block. Release them last.
        for rank in range(self.case['compute']['ranks']):
            (self.directory/f'block_{rank}.bin').unlink()
        print('----> Saved solution.vti and fields.npz. Removed temporary rank files.')
        print('----> Maximum absolute divergence [1/s] = %.6e' % abs(fields['divergence']).max())
        return fields

    def main(self):
        """
        Execute the complete finite-volume case.

        Parameters:
        -----------
        self.path : Path
            Selected simulation inputs.

        Returns:
        --------
        dict of reconstructed velocity, pressure, diagnostics and fluxes.
        """
        start = time.perf_counter()
        self.pre_process()
        with (self.directory/'run.log').open('w',buffering=1) as stream, redirect_stdout(Tee(stream)):
            self.log_settings()
            try:
                self.run_solver()
                fields = self.post_process()
            except Exception as error:
                print(f'----> Calculation failed: {error}')
                raise
            print('\n'+' Run summary '.center(100,'='))
            print('----> Status:', 'Physical steps complete' if self.transient else
                  ('Steady equations converged' if self.converged else 'Iteration cap reached (unconverged)'))
            print('----> Total case wall time = %.3f s' % (time.perf_counter()-start))
            print('----> Output directory:',self.directory.resolve())
        return fields


def main(args=None):
    """
    Select a case and run it once.

    Parameters:
    -----------
    args : sequence of CLI strings or None for sys.argv

    Returns:
    --------
    dict of globally assembled fields after all ranks complete.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('case',nargs='?',default='cavity.toml')
    return Simulation(parser.parse_args(args).case).main()


if __name__ == '__main__':
    main()
