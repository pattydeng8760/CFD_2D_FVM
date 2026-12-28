"""Start one native MPI job per case and stream progress to the runner."""
from pathlib import Path
import os
import subprocess
import shutil


def solve(case, args, directory):
    """
    Execute the compiled finite-volume solver and mirror rank zero reports.

    Parameters:
    -----------
    case : dict
        Parsed case with compute.ranks.
    args : list
        Ordered grid, physics, solver and optional startup controls from pre.case.
    directory : Path
        Unique output directory for this calculation.

    Returns:
    --------
    bool, convergence status. A process failure raises CalledProcessError.
    """
    root = Path(__file__).resolve().parents[1]
    executable = root/'solver/cfd_mpi'
    local = root/'.mpi/bin/mpiexec'
    launcher = os.environ.get('MPIEXEC',str(local) if local.exists() else shutil.which('mpiexec'))
    if not launcher or not executable.exists():
        raise RuntimeError('Check MPI installation and run make before solving')

    # One process per block. MPI here runs the compiled program directly.
    command = [launcher,'-n',str(case['compute']['ranks']),str(executable),*map(str,args)]
    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    with subprocess.Popen(command,cwd=directory,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,env=env) as job:
        converged = False
        for line in job.stdout:
            print(line.rstrip(),flush=True)
            if line.strip() in ('Converged','Time integration complete'):
                converged = True
        if job.wait():
            raise subprocess.CalledProcessError(job.returncode,command)
    return converged
