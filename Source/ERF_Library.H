#ifndef ERF_LIBRARY_H_
#define ERF_LIBRARY_H_

/** \file ERF_Library.H
 *  C interface of the shared library of ERF (CMake option ERF_ENABLE_LIBRARY): another
 *  program sets up a simulation on its own MPI communicator, takes time steps, reads and
 *  writes the state, and evaluates the right-hand side of the dycore.
 *
 *  Scope: one simulation at a time.  MPI must be initialized by the caller, which also
 *  finalizes it.  Functions return 0 on success; otherwise ERFLibraryError() gives the
 *  message.
 *
 *  A state is the five variables below, so ERFLibraryCreate rejects what they or the
 *  right-hand side of the dycore cannot represent: more than one level, a level that is not
 *  FullyCompressible, moisture, a turbulence closure with a prognostic TKE, moving terrain
 *  and embedded boundaries, radiation, land-surface and surface-layer models,
 *  force-restore land, wind farms, immersed surface energy balance, structures, SHOC and MYNN-EDMF
 *  tendencies, turbulent inflow perturbations, lateral boundary data from real cases,
 *  rho theta forcing after the step, w damping and implicit Rayleigh damping of w.
 *
 *  Other conserved variables (passive scalars) are not part of a state: they keep their
 *  values when a state is set, and have no right-hand side here.  The damping of the
 *  acoustic substeps (beta_s, beta_d) acts in time steps only.
 *
 *  A state holds, box after box of this rank (ERFLibraryBoxes), the ERF_LIBRARY_NVARS
 *  variables one after the other: density, density times potential temperature, and the x, y
 *  and z momenta.  Each variable is given on the cells of the box, x fastest; a momentum is
 *  the one on the lower face of the cell along its direction.  The faces on the upper side
 *  of the domain are not part of a state: the boundary conditions give them, and where they
 *  do not (an outflow face), they take the value of the face below.
 *
 *  Arrays of states are in the memory of the device in a GPU build (ERFLibraryOnGPU).
 */

#define ERF_LIBRARY_VERSION 1
#define ERF_LIBRARY_NVARS 5

#ifdef __cplusplus
extern "C" {
#endif

/** A simulation */
typedef struct ERFInstance ERFInstance;

/** ERF_LIBRARY_VERSION of the library */
int ERFLibraryVersion (void);

/** 1 if the library computes on GPUs: "cuda", "hip" or "sycl" in ERFLibraryBackend */
int ERFLibraryOnGPU (void);

/** "cpu", "cuda", "hip" or "sycl" */
const char* ERFLibraryBackend (void);

/** The message of the last error */
const char* ERFLibraryError (void);

/** Set up a simulation.  fcomm: the Fortran handle of the communicator (ignored without
 *  MPI).  argv: the arguments of the ERF executable after its name, an inputs file and any
 *  number of key=value pairs.  Collective. */
int ERFLibraryCreate (ERFInstance** instance, int fcomm, int argc, const char* const* argv);

/** The number of boxes of this rank */
int ERFLibraryNumBoxes (ERFInstance* instance, int* nboxes);

/** The cells of the boxes of this rank: lo (included) and hi (excluded), 3 per box */
int ERFLibraryBoxes (ERFInstance* instance, int* lo, int* hi);

/** The state of the simulation.  Collective. */
int ERFLibraryGetState (ERFInstance* instance, double* u);

/** Replace the state of the simulation, at time t.  Collective. */
int ERFLibrarySetState (ERFInstance* instance, const double* u, double t);

/** Take one time step of size dt, which must be erf.fixed_dt.  An error if ERF takes a step
 *  of another size.  Collective. */
int ERFLibraryStep (ERFInstance* instance, double dt);

/** The time derivative dudt of the state u at time t: the right-hand side of the dycore
 *  without acoustic substepping, with all vertical diffusion explicit (erf.vert_implicit_fac
 *  is taken as 0 in this call).  dt: the time step of the terms that use one.  The state of
 *  the simulation is replaced by u.  Collective. */
int ERFLibraryRHS (ERFInstance* instance, const double* u, double t, double dt, double* dudt);

/** End the simulation and set *instance to NULL.  Collective. */
int ERFLibraryDestroy (ERFInstance** instance);

#ifdef __cplusplus
}
#endif

#endif
