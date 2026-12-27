/** \file ERF_Library.cpp
 *  The C interface of ERF_Library.H.
 */

#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include "ERF.H"
#include "ERF_InputsName.H"
#include "ERF_Library.H"
#include "ERF_Utils.H"

using namespace amrex;

// In main.cpp
void add_par ();

namespace {

std::string last_error;

// Run f and turn an exception into a return code
template <typename F>
int guarded (F&& f)
{
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    }
}

void require (bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

// Defaults of the library, where the inputs do not set them
void add_library_par ()
{
    add_par();
    ParmParse pp("amrex");
    // Errors are returned to the caller, whose signal handlers stay
    pp.add("throw_exception", 1);
    pp.add("signal_handling", 0);
    // The caller needs device memory too: take it as it is used, not most of it at the start
    Long arena_init_size = 0;
    if (!pp.query("the_arena_init_size", arena_init_size)) {
        pp.add("the_arena_init_size", Long(1L << 28));
    }
}

} // namespace

// The simulation; a friend of ERF
struct ERFInstance
{
    AMReX* amrex_instance = nullptr;
    std::unique_ptr<ERF> erf;

    // Reject what the five variables of a state, or the right-hand side of the dycore,
    // cannot represent (the scope of ERF_Library.H)
    void check () const
    {
        const SolverChoice& sc = ERF::solverChoice;
        require(erf->maxLevel() == 0, "ERF library: only one level (amr.max_level = 0)");
        require(sc.compressibility_type[0] == CompressibilityType::FullyCompressible,
                "ERF library: only erf.compressibility_type = FullyCompressible");
        require(sc.moisture_type == MoistureType::None,
                "ERF library: no moisture model (erf.moisture_model = None)");
        require(!sc.turbChoice[0].use_tke,
                "ERF library: no turbulence closure with a prognostic TKE");
        require(sc.terrain_type != TerrainType::MovingFittedMesh &&
                sc.terrain_type != TerrainType::EB,
                "ERF library: no moving terrain and no embedded boundaries");
        require(sc.rad_type == RadiationType::None, "ERF library: no radiation model");
        require(sc.lsm_type == LandSurfaceType::None, "ERF library: no land-surface model");
        for (OrientationIter oit; oit; ++oit) {
            require(erf->phys_bc_type[oit()] != ERF_BC::surface_layer,
                    "ERF library: no surface_layer boundaries");
        }
        require(!erf->force_restore_land.active(), "ERF library: no force-restore land model");
        require(sc.windfarm_type == WindFarmType::None, "ERF library: no wind farm model");
        require(!erf->ibseb_params.enable,
                "ERF library: no immersed surface energy balance");
#ifdef ERF_USE_MOVING_BODIES
        require(!erf->m_structure_model, "ERF library: no structures");
#endif
        require(!sc.turbChoice[0].uses_shoc_family(), "ERF library: no SHOC");
        require(!(sc.turbChoice[0].pbl_type == PBLType::MYNNEDMF &&
                  sc.turbChoice[0].mynnedmf_tendencies),
                "ERF library: no MYNN-EDMF tendencies");
        require(!sc.use_perturbation(0), "ERF library: no turbulent inflow perturbations");
        require(!sc.use_real_bcs, "ERF library: no lateral boundary data of real cases");
        require(!(sc.custom_rhotheta_forcing && sc.custom_rhotheta_forcing_after_step),
                "ERF library: no rho theta forcing after the step");
        require(!sc.dampingChoice.w_damping && !sc.rayleigh_implicit_w(0),
                "ERF library: no w damping and no implicit Rayleigh damping of w");
    }

    // Copy the cells of the boxes of this rank between a state and the components comps of
    // five MultiFabs, one per variable.  Of a momentum, on faces, these are the lower faces.
    static void to_state (const Vector<const MultiFab*>& mfs, const Vector<int>& comps, double* u)
    {
        Long offset = 0;
        for (MFIter mfi(*mfs[0], false); mfi.isValid(); ++mfi) {
            const Box bx = mfi.validbox();
            const Long npts = bx.numPts();
            const auto lo = amrex::lbound(bx);
            const auto len = amrex::length(bx);
            for (int v = 0; v < ERF_LIBRARY_NVARS; ++v) {
                const int comp = comps[v];
                double* out = u + offset + v*npts;
                auto const& a = mfs[v]->const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const Long at = (i-lo.x) + len.x*((j-lo.y) + Long(len.y)*(k-lo.z));
                    out[at] = static_cast<double>(a(i,j,k,comp));
                });
            }
            offset += ERF_LIBRARY_NVARS*npts;
        }
        Gpu::streamSynchronize();
    }

    static void from_state (const double* u, const Vector<MultiFab*>& mfs, const Vector<int>& comps)
    {
        Long offset = 0;
        for (MFIter mfi(*mfs[0], false); mfi.isValid(); ++mfi) {
            const Box bx = mfi.validbox();
            const Long npts = bx.numPts();
            const auto lo = amrex::lbound(bx);
            const auto len = amrex::length(bx);
            for (int v = 0; v < ERF_LIBRARY_NVARS; ++v) {
                const int comp = comps[v];
                const double* in = u + offset + v*npts;
                auto const& a = mfs[v]->array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const Long at = (i-lo.x) + len.x*((j-lo.y) + Long(len.y)*(k-lo.z));
                    a(i,j,k,comp) = static_cast<Real>(in[at]);
                });
            }
            offset += ERF_LIBRARY_NVARS*npts;
        }
        Gpu::streamSynchronize();
    }

    // The conserved variables of the state, on the boxes of the simulation
    const MultiFab& conserved () const { return erf->vars_new[0][Vars::cons]; }

    // Momenta of the state of the simulation, as ERF forms them at the start of a step
    void momenta (MultiFab& xmom, MultiFab& ymom, MultiFab& zmom) const
    {
        MultiFab& cons = erf->vars_new[0][Vars::cons];
        xmom.define(erf->rU_old[0].boxArray(), cons.DistributionMap(), 1, erf->rU_old[0].nGrowVect());
        ymom.define(erf->rV_old[0].boxArray(), cons.DistributionMap(), 1, erf->rV_old[0].nGrowVect());
        zmom.define(erf->rW_old[0].boxArray(), cons.DistributionMap(), 1, erf->rW_old[0].nGrowVect());
        VelocityToMomentum(erf->vars_new[0][Vars::xvel], IntVect(0),
                           erf->vars_new[0][Vars::yvel], IntVect(0),
                           erf->vars_new[0][Vars::zvel], IntVect(0),
                           cons, xmom, ymom, zmom,
                           erf->Geom(0).Domain(), erf->domain_bcs_type);
    }

    void get_state (double* u) const
    {
        MultiFab xmom, ymom, zmom;
        momenta(xmom, ymom, zmom);
        const MultiFab& cons = erf->vars_new[0][Vars::cons];
        to_state({&cons, &cons, &xmom, &ymom, &zmom}, {Rho_comp, RhoTheta_comp, 0, 0, 0}, u);
    }

    void set_state (const double* u, double t)
    {
        MultiFab& cons = erf->vars_new[0][Vars::cons];
        const Geometry& geom = erf->Geom(0);
        const Box domain = geom.Domain();

        // The momenta on the lower faces, held on cells with a ghost cell, which gives the
        // upper face of a box from its neighbor, periodic ones included
        MultiFab low(cons.boxArray(), cons.DistributionMap(), AMREX_SPACEDIM, 1);
        low.setVal(0);
        from_state(u, {&cons, &cons, &low, &low, &low}, {Rho_comp, RhoTheta_comp, 0, 1, 2});
        low.FillBoundary(geom.periodicity());

        Vector<MultiFab> mom(AMREX_SPACEDIM);
        Vector<MultiFab*> vel = {&erf->vars_new[0][Vars::xvel], &erf->vars_new[0][Vars::yvel],
                                 &erf->vars_new[0][Vars::zvel]};
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            mom[dir].define(amrex::convert(cons.boxArray(), IntVect::TheDimensionVector(dir)),
                            cons.DistributionMap(), 1, vel[dir]->nGrowVect());
            mom[dir].setVal(0);
            const bool periodic = geom.isPeriodic(dir);
            const int top = domain.bigEnd(dir) + 1;
            for (MFIter mfi(mom[dir], false); mfi.isValid(); ++mfi) {
                auto const& m = mom[dir].array(mfi);
                auto const& c = low.const_array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    IntVect iv(i,j,k);
                    // An upper face of the domain takes the value of the face below it
                    if (!periodic && iv[dir] == top) { iv[dir] -= 1; }
                    m(i,j,k) = c(iv,dir);
                });
            }
        }

        // Densities of the ghost cells, then velocities from momenta, then all ghost cells
        erf->FillPatchCrseLevel(0, t, {&cons, vel[0], vel[1], vel[2]}, true);
        MomentumToVelocity(*vel[0], *vel[1], *vel[2], cons, mom[0], mom[1], mom[2],
                           domain, erf->domain_bcs_type);
        erf->FillPatchCrseLevel(0, t, {&cons, vel[0], vel[1], vel[2]});
        erf->t_new[0] = t;
        Gpu::streamSynchronize();
    }

    void step (double dt)
    {
        const double t = erf->t_new[0];
        const double taken = erf->EvolveOneStep(t, dt);
        require(std::abs(taken - dt) <= 1.e-10*dt,
                "ERF library: ERF took a time step of " + std::to_string(taken) + " instead of " +
                std::to_string(dt) + " (set erf.fixed_dt, below the limit of erf.cfl)");
    }

    // While it lives, Advance only fills f, with all vertical diffusion explicit: an implicit
    // part would make f depend on dt.  Its end undoes this and the swap of the states in
    // Advance, also after an error.
    struct RightHandSideOnly
    {
        RightHandSideOnly (ERF& a_erf, Vector<MultiFab>& f)
            : erf(a_erf), vert_implicit_fac(ERF::solverChoice.vert_implicit_fac[0])
        {
            for (auto& fac : ERF::solverChoice.vert_implicit_fac[0]) { fac = 0; }
            erf.m_rhs_only = &f;
        }
        ~RightHandSideOnly ()
        {
            erf.m_rhs_only = nullptr;
            ERF::solverChoice.vert_implicit_fac[0] = vert_implicit_fac;
            std::swap(erf.vars_old[0], erf.vars_new[0]);
        }
        RightHandSideOnly (const RightHandSideOnly&) = delete;
        RightHandSideOnly& operator= (const RightHandSideOnly&) = delete;

        ERF& erf;
        const Vector<Real> vert_implicit_fac;
    };

    void rhs (const double* u, double t, double dt, double* dudt)
    {
        set_state(u, t);
        erf->dt[0] = dt;

        // The arrays of the right-hand side, as the time integrator has them
        const MultiFab& cons = erf->vars_new[0][Vars::cons];
        Vector<MultiFab> f(IntVars::NumTypes);
        f[IntVars::cons].define(cons.boxArray(), cons.DistributionMap(), cons.nComp(),
                                cons.nGrowVect());
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            f[IntVars::xmom+dir].define(
                amrex::convert(cons.boxArray(), IntVect::TheDimensionVector(dir)),
                cons.DistributionMap(), 1, cons.nGrowVect());
        }
        for (auto& mf : f) { mf.setVal(0); }

        {
            const RightHandSideOnly only(*erf, f);
            erf->Advance(0, t, dt, erf->istep[0], 1);
        }

        to_state({&f[IntVars::cons], &f[IntVars::cons], &f[IntVars::xmom], &f[IntVars::ymom],
                  &f[IntVars::zmom]},
                 {Rho_comp, RhoTheta_comp, 0, 0, 0}, dudt);
    }
};

namespace {
bool instance_exists = false;
}

int ERFLibraryVersion () { return ERF_LIBRARY_VERSION; }

int ERFLibraryOnGPU ()
{
#ifdef AMREX_USE_GPU
    return 1;
#else
    return 0;
#endif
}

const char* ERFLibraryBackend ()
{
#if defined(AMREX_USE_CUDA)
    return "cuda";
#elif defined(AMREX_USE_HIP)
    return "hip";
#elif defined(AMREX_USE_SYCL)
    return "sycl";
#else
    return "cpu";
#endif
}

const char* ERFLibraryError () { return last_error.c_str(); }

int ERFLibraryCreate (ERFInstance** instance, int fcomm, int argc, const char* const* argv)
{
    return guarded([&] {
        require(!instance_exists, "ERF library: only one simulation at a time");
        require(argc >= 1, "ERF library: no inputs file");

        // The arguments as the ERF executable gets them
        std::vector<std::string> args = {"erf"};
        args.insert(args.end(), argv, argv + argc);
        std::vector<char*> pointers;
        for (auto& a : args) { pointers.push_back(a.data()); }
        pointers.push_back(nullptr);
        int n = static_cast<int>(args.size());
        char** v = pointers.data();

        auto sim = std::make_unique<ERFInstance>();
#ifdef AMREX_USE_MPI
        MPI_Comm comm = MPI_Comm_f2c(static_cast<MPI_Fint>(fcomm));
#else
        amrex::ignore_unused(fcomm);
        MPI_Comm comm = MPI_COMM_WORLD;
#endif
        sim->amrex_instance = amrex::Initialize(n, v, true, comm, add_library_par);
        inputs_name = args[1];
        try {
            sim->erf = std::make_unique<ERF>();
            sim->erf->InitData();
            sim->check();
        } catch (...) {
            sim->erf.reset();
            amrex::Finalize(sim->amrex_instance);
            throw;
        }
        instance_exists = true;
        *instance = sim.release();
    });
}

int ERFLibraryNumBoxes (ERFInstance* instance, int* nboxes)
{
    return guarded([&] {
        *nboxes = instance->conserved().local_size();
    });
}

int ERFLibraryBoxes (ERFInstance* instance, int* lo, int* hi)
{
    return guarded([&] {
        int b = 0;
        for (MFIter mfi(instance->conserved(), false); mfi.isValid(); ++mfi, ++b) {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                lo[3*b+d] = mfi.validbox().smallEnd(d);
                hi[3*b+d] = mfi.validbox().bigEnd(d) + 1;
            }
        }
    });
}

int ERFLibraryGetState (ERFInstance* instance, double* u)
{
    return guarded([&] { instance->get_state(u); });
}

int ERFLibrarySetState (ERFInstance* instance, const double* u, double t)
{
    return guarded([&] { instance->set_state(u, t); });
}

int ERFLibraryStep (ERFInstance* instance, double dt)
{
    return guarded([&] { instance->step(dt); });
}

int ERFLibraryRHS (ERFInstance* instance, const double* u, double t, double dt, double* dudt)
{
    return guarded([&] { instance->rhs(u, t, dt, dudt); });
}

int ERFLibraryDestroy (ERFInstance** instance)
{
    return guarded([&] {
        if (instance == nullptr || *instance == nullptr) { return; }
        AMReX* amrex_instance = (*instance)->amrex_instance;
        delete *instance;
        *instance = nullptr;
        instance_exists = false;
        amrex::Finalize(amrex_instance);
    });
}
