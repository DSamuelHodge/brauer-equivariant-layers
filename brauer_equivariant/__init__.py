"""PyTorch implementation of Pearce-Crump's algorithm for Brauer's group equivariant layers.

Reference:
    Edward Pearce-Crump, "An Algorithm for Computing with Brauer's Group Equivariant
    Neural Network Layers", arXiv:2304.14165 (2023).
"""

from .algorithm import (
    CompiledDiagramPlan,
    SparseTopPairOutput,
    compile_diagram_plan,
    estimate_so_flops,
    matrix_mult,
    matrix_mult_einsum,
    permute,
    planar_mult,
)
from .basis import (
    BasisReduction,
    compute_diagram_gram,
    lazy_gram_cholesky_reduce,
    reduce_diagram_basis,
    safe_svd,
    standard_svd,
)
from .fusion import (
    FusionStats,
    fuse_equivariant_layers,
    prune_diagrams_for_symmetry,
)
from .audit import (
    audit_periodic_crystal,
    audit_rigid_body,
    format_audit_markdown,
)
from .benchmarks import (
    FlopsComparison,
    SOCostModel,
    benchmark_diagram,
    compute_flops,
    estimate_so_cost_model,
    get_device,
)
from .dense import (
    build_equivariant_matrix,
    build_grood_matrix,
    build_partition_matrix,
    build_symplectic_matrix,
    naive_matrix_mult,
)
from .diagrams import (
    Group,
    PartitionDiagram,
    double_factorial,
    generate_brauer_diagrams,
    generate_diagrams,
    generate_grood_diagrams,
    generate_partition_diagrams,
)
from .factor import (
    PlanarFactorization,
    factor,
    format_perm_cycles,
    inverse_perm,
    perm_to_cycles,
    perm_to_diagram,
)
from .groups import (
    apply_group_action,
    levi_civita_indices,
    sample_group_element,
    symplectic_form,
)
from .layers import (
    EquivariantLinear,
    EquivariantMLP,
    EquivariantTensorNormActivation,
    OrthogonalAlgebraicLayer,
    OrthogonalLinear,
    SpecialOrthogonalLinear,
    SymmetricLinear,
    SymplecticAlgebraicLayer,
    SymplecticChannelMixingActivation,
    SymplecticInvariantActivation,
    SymplecticLinear,
)
from .physical import (
    BrauerCartesianInteraction,
    BrauerInvariantReadout,
    BrauerPeriodicCrystalPotential,
    BrauerRigidBodyPotential,
    LiePoissonSplittingIntegrator,
    apply_cutoff,
    cosine_cutoff,
    energy_force_stress,
    energy_force_torque,
    mat3x3_from_sym6,
    periodic_radius_graph,
    polynomial_cutoff,
    so3_exp,
    so3_hat,
    so3_vee,
    sym6_from_3x3,
    u6_from_u,
)
from .training import (
    CUDAGraphForceTrainer,
    measure_single_step_memory,
)
from .triton_kernels import (
    compile_fused_plan,
    triton_available,
    triton_brauer_o_2_2,
    triton_brauer_sp_2_2,
    triton_contract_bottom_pair_ortho,
    triton_contract_bottom_pair_symp,
    triton_symplectic_gram,
)

__all__ = [
    # Diagrams & groups
    "Group",
    "PartitionDiagram",
    "double_factorial",
    "generate_brauer_diagrams",
    "generate_grood_diagrams",
    "generate_partition_diagrams",
    "generate_diagrams",
    # Factorization
    "PlanarFactorization",
    "factor",
    "inverse_perm",
    "perm_to_cycles",
    "format_perm_cycles",
    "perm_to_diagram",
    # Core Algorithm 1
    "permute",
    "planar_mult",
    "matrix_mult",
    "matrix_mult_einsum",
    "compile_diagram_plan",
    "CompiledDiagramPlan",
    "SparseTopPairOutput",
    "estimate_so_flops",
    # Minimal-basis reduction & Safe-SVD
    "BasisReduction",
    "safe_svd",
    "standard_svd",
    "compute_diagram_gram",
    "reduce_diagram_basis",
    "lazy_gram_cholesky_reduce",
    # Monoidal fusion & pruning
    "FusionStats",
    "fuse_equivariant_layers",
    "prune_diagrams_for_symmetry",
    # Dense reference
    "build_partition_matrix",
    "build_symplectic_matrix",
    "build_grood_matrix",
    "build_equivariant_matrix",
    "naive_matrix_mult",
    # Group utilities
    "symplectic_form",
    "levi_civita_indices",
    "sample_group_element",
    "apply_group_action",
    # PyTorch nn.Module layers
    "EquivariantLinear",
    "OrthogonalLinear",
    "SymplecticLinear",
    "SpecialOrthogonalLinear",
    "SymmetricLinear",
    "EquivariantTensorNormActivation",
    "SymplecticInvariantActivation",
    "SymplecticChannelMixingActivation",
    "SymplecticAlgebraicLayer",
    "OrthogonalAlgebraicLayer",
    "EquivariantMLP",
    # Benchmarks
    "FlopsComparison",
    "SOCostModel",
    "compute_flops",
    "estimate_so_cost_model",
    "benchmark_diagram",
    "get_device",
    # Optional Triton kernels (automatic PyTorch fallback on CPU)
    "triton_available",
    "triton_contract_bottom_pair_ortho",
    "triton_contract_bottom_pair_symp",
    "triton_symplectic_gram",
    "triton_brauer_o_2_2",
    "triton_brauer_sp_2_2",
    "compile_fused_plan",
    # Reusable Cartesian physical backbone, training & guarantee audit
    "cosine_cutoff",
    "polynomial_cutoff",
    "apply_cutoff",
    "u6_from_u",
    "sym6_from_3x3",
    "mat3x3_from_sym6",
    "periodic_radius_graph",
    "energy_force_stress",
    "so3_hat",
    "so3_vee",
    "so3_exp",
    "energy_force_torque",
    "BrauerCartesianInteraction",
    "BrauerInvariantReadout",
    "BrauerPeriodicCrystalPotential",
    "BrauerRigidBodyPotential",
    "LiePoissonSplittingIntegrator",
    "CUDAGraphForceTrainer",
    "measure_single_step_memory",
    "audit_periodic_crystal",
    "audit_rigid_body",
    "format_audit_markdown",
]
