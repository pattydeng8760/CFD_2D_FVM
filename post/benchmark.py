"""Profile checks for the square Re 100 reference case only."""
import numpy as np


def compare_cavity(directory,m,fields,case):
    """
    Compare selected Ghia centerline samples only when case conditions match.

    Parameters:
    -----------
    directory, m : Path, Mesh
        Output directory and unit-square geometry.
    fields, case : dict
        Global velocities (nx, ny) and physical data.

    Returns:
    --------
    None. Saves signed profile errors for matching Re 100 cavities.
    """
    walls = case['boundary']
    fluid = case['fluid']
    # The Ghia profiles assume no slip on all four walls.
    if any(w['type']=='slip' or w.get('slip_length',0.) for w in walls.values()):
        return
    speed = walls['north']['u']
    re = speed*m.length_x*fluid['density']/fluid['dynamic_viscosity']
    if (m.length_x != m.length_y or not np.isclose(re,100,rtol=1e-12,atol=0)
            or walls['south']['u'] or walls['west']['v'] or walls['east']['v']):
        return

    # Sample each geometric cut at half width and interpolate to Ghia et al. (1982).
    rows = []
    for key,q,z,target in [
        ('u',fields['u'],[.1719,.4531,.5,.7344,.9531],[-.10150,-.21090,-.20581,.00332,.68717]),
        ('v',fields['v'].T,[.0938,.2344,.5,.8047,.9063],[.12317,.17527,.05454,-.24533,-.16914])]:
        coord = (np.arange(q.shape[0])+.5)/q.shape[0]
        profile = np.array([np.interp(.5,coord,line) for line in q.T])/speed
        locations = (np.arange(q.shape[1])+.5)/q.shape[1]
        computed = np.interp(z,np.r_[0,locations,1],np.r_[0,profile,float(key=='u')])
        error = computed-target
        rows.extend((key,*values) for values in zip(z,computed,target,error))
        print(f'----> Ghia {key} maximum sampled error / U = {abs(error).max():.6g}')
    np.savetxt(directory/'ghia.csv',rows,delimiter=',',fmt='%s',
               header='component,position,computed,reference,error',comments='')
