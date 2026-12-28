/// @file time_stepping.h
/// @brief Transient finite-volume solver interface.
#ifndef CFD_TIME_STEPPING_H
#define CFD_TIME_STEPPING_H
#include "finite_volume.h"

/// @brief Advance steps with distributed PISO, keeping the stage fields local.
/// @param b,c MPI partition and time settings.
/// @param f In/out local flow (nx+2, ny+2) with one halo layer.
/// @return True after completing the requested physical steps.
bool advance(const Block& b,const Case& c,Flow& f);

#endif
