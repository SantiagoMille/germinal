"""
PyRosetta utility functions from BindCraft.

Attribution:
This module is adapted from the PyRosetta utilities in the BindCraft project:
https://github.com/martinpacesa/BindCraft

If you use these utilities, please cite:
Pacesa, M., Nickel, L., Schellhaas, C. et al. One-shot design of functional protein binders with BindCraft. Nature (2025). https://doi.org/10.1038/s41586-025-09429-6

"""

import os
import uuid
import multiprocessing
import pyrosetta as pr
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.select.residue_selector import ChainSelector
from pyrosetta.rosetta.protocols.simple_moves import AlignChainMover
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.core.simple_metrics.metrics import RMSDMetric
from pyrosetta.rosetta.core.select import get_residues_from_subset
from pyrosetta.rosetta.core.io import pose_from_pose
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector
from pyrosetta.rosetta.core.select.residue_selector import NeighborhoodResidueSelector
from germinal.utils.utils import hotspot_residues, clean_pdb
from collections import defaultdict
import numpy as np
from pyrosetta.rosetta.core.pack.guidance_scoreterms.sap import calculate_per_res_sap
from pyrosetta.rosetta.core.select.residue_selector import TrueResidueSelector
from pyrosetta.rosetta.core.select.residue_selector import (
    SecondaryStructureSelector,
    ChainSelector,
    AndResidueSelector,
)
from pyrosetta.rosetta.core.scoring.sc import ShapeComplementarityCalculator
from pyrosetta.rosetta.core.scoring.dssp import Dssp


def calculate_loop_sc(pose, binder_chain="B", target_chain="A"):
    """
    Calculate shape complementarity between loop residues on chain A
    and all residues on chain B, with automatic loop detection.

    Args:
        pose: The Rosetta pose
        chain_A: Chain ID (int) containing the loops
        chain_B: Chain ID (int) to compare against

    Returns:
        float: Shape complementarity score
    """

    # Run DSSP to get secondary structure assignment
    dssp = Dssp(pose)
    dssp.insert_ss_into_pose(pose)

    # Select residues in binder chain with loop secondary structure
    ss_selector = SecondaryStructureSelector()
    ss_selector.set_selected_ss("L")
    chain_selector = ChainSelector(binder_chain)
    loop_selector = AndResidueSelector(ss_selector, chain_selector)
    residue_mask = loop_selector.apply(pose)
    loop_residues = []
    for i, selected in enumerate(residue_mask, 1):
        if selected:
            loop_residues.append(i)

    # Create calculator instance
    sc_calc = ShapeComplementarityCalculator()
    sc_calc.Init()

    # Add loop residues from chain A
    tot_atoms = 0
    for res_id in loop_residues:
        residue = pose.residue(res_id)
        tot_atoms += residue.natoms()
        sc_calc.AddResidue(1, residue)  # 1 = first molecule in comparison

    # Add all residues from chain B
    target_chain = target_chain.split(",") if isinstance(target_chain, str) else target_chain
    for res_id in range(1, pose.total_residue() + 1):
        if pose.chain(res_id) in target_chain:
            residue = pose.residue(res_id)
            tot_atoms += residue.natoms()
            sc_calc.AddResidue(2, residue)  # 2 = second molecule in comparison

    # Calculate the shape complementarity
    sc_calc.Calc()

    # Get results
    results = sc_calc.GetResults()
    sc_score = results.sc
    sc_area = results.area

    return sc_score, sc_area


# Rosetta interface scores
def score_interface(pdb_file, binder_chain="B", target_chain="A", *, pose=None, compute_loop_sc=False):
    pose = pr.pose_from_pdb(pdb_file) if pose is None else pose.clone()

    # analyze interface statistics
    iam = InterfaceAnalyzerMover()
    t_chains = "".join(c.strip() for c in (target_chain.split(",") if isinstance(target_chain, str) else target_chain) if c.strip())
    iam.set_interface(f"{t_chains}_{binder_chain}")
    scorefxn = pr.get_fa_scorefxn()
    iam.set_scorefunction(scorefxn)
    iam.set_compute_packstat(True)
    iam.set_compute_interface_energy(True)
    iam.set_calc_dSASA(True)
    iam.set_calc_hbond_sasaE(True)
    iam.set_compute_interface_sc(True)
    iam.set_pack_separated(True)
    iam.apply(pose)

    # Initialize dictionary with all amino acids
    interface_AA = {aa: 0 for aa in "ACDEFGHIKLMNPQRSTVWY"}

    # Initialize list to store PDB residue IDs at the interface
    interface_residues_set = hotspot_residues(
        pdb_file, binder_chain, target_chain=target_chain
    )
    interface_residues_pdb_ids = []

    # Iterate over the interface residues
    for pdb_res_num, aa_type in interface_residues_set.items():
        # Increase the count for this amino acid type
        interface_AA[aa_type] += 1

        # Append the binder_chain and the PDB residue number to the list
        interface_residues_pdb_ids.append(f"{binder_chain}{pdb_res_num}")

    # count interface residues
    interface_nres = len(interface_residues_pdb_ids)

    # Convert the list into a comma-separated string
    interface_residues_pdb_ids_str = ",".join(interface_residues_pdb_ids)

    # Calculate the percentage of hydrophobic residues at the interface of the binder
    hydrophobic_aa = set("ACFILMPVWY")
    hydrophobic_count = sum(interface_AA[aa] for aa in hydrophobic_aa)
    if interface_nres != 0:
        interface_hydrophobicity = (hydrophobic_count / interface_nres) * 100
    else:
        interface_hydrophobicity = 0

    # retrieve statistics
    interfacescore = iam.get_all_data()
    interface_sc = interfacescore.sc_value  # shape complementarity
    interface_loop_sc, interface_loop_sc_area = (
        calculate_loop_sc(pose, binder_chain, target_chain) if compute_loop_sc else (None, None)
    )
    interface_interface_hbonds = (
        interfacescore.interface_hbonds
    )  # number of interface H-bonds
    interface_dG = iam.get_interface_dG()  # interface dG
    interface_dSASA = (
        iam.get_interface_delta_sasa()
    )  # interface dSASA (interface surface area)
    interface_packstat = iam.get_interface_packstat()  # interface pack stat score
    interface_dG_SASA_ratio = (
        interfacescore.dG_dSASA_ratio * 100
    )  # ratio of dG/dSASA (normalised energy for interface area size)
    buns_filter = XmlObjects.static_get_filter(
        '<BuriedUnsatHbonds report_all_heavy_atom_unsats="true" scorefxn="scorefxn" ignore_surface_res="false" use_ddG_style="true" dalphaball_sasa="1" probe_radius="1.1" burial_cutoff_apo="0.2" confidence="0" />'
    )
    interface_delta_unsat_hbonds = buns_filter.report_sm(pose)

    if interface_nres != 0:
        interface_hbond_percentage = (
            interface_interface_hbonds / interface_nres
        ) * 100  # Hbonds per interface size percentage
        interface_bunsch_percentage = (
            interface_delta_unsat_hbonds / interface_nres
        ) * 100  # Unsaturated H-bonds per percentage
    else:
        interface_hbond_percentage = None
        interface_bunsch_percentage = None

    # calculate binder energy score
    chain_design = ChainSelector(binder_chain)
    tem = pr.rosetta.core.simple_metrics.metrics.TotalEnergyMetric()
    tem.set_scorefunction(scorefxn)
    tem.set_residue_selector(chain_design)
    binder_score = tem.calculate(pose)

    # calculate binder SASA fraction
    bsasa = pr.rosetta.core.simple_metrics.metrics.SasaMetric()
    bsasa.set_residue_selector(chain_design)
    binder_sasa = bsasa.calculate(pose)

    if binder_sasa > 0:
        interface_binder_fraction = (interface_dSASA / binder_sasa) * 100
    else:
        interface_binder_fraction = 0

    # calculate surface hydrophobicity
    binder_pose = {
        pose.pdb_info().chain(pose.conformation().chain_begin(i)): p
        for i, p in zip(range(1, pose.num_chains() + 1), pose.split_by_chain())
    }[binder_chain]

    layer_sel = pr.rosetta.core.select.residue_selector.LayerSelector()
    layer_sel.set_layers(pick_core=False, pick_boundary=False, pick_surface=True)
    surface_res = layer_sel.apply(binder_pose)

    exp_apol_count = 0
    total_count = 0

    # count apolar and aromatic residues at the surface
    for i in range(1, len(surface_res) + 1):
        if surface_res[i] == True:
            res = binder_pose.residue(i)

            # count apolar and aromatic residues as hydrophobic
            if (
                res.is_apolar() == True
                or res.name() == "PHE"
                or res.name() == "TRP"
                or res.name() == "TYR"
            ):
                exp_apol_count += 1
            total_count += 1

    surface_hydrophobicity = exp_apol_count / total_count

    # output interface score array and amino acid counts at the interface
    interface_scores = {
        "binder_score": binder_score,
        "surface_hydrophobicity": surface_hydrophobicity,
        "interface_sc": interface_sc,
        "interface_loop_sc": interface_loop_sc,
        "interface_loop_sc_area": interface_loop_sc_area,
        "interface_packstat": interface_packstat,
        "interface_dG": interface_dG,
        "interface_dSASA": interface_dSASA,
        "interface_dG_SASA_ratio": interface_dG_SASA_ratio,
        "interface_fraction": interface_binder_fraction,
        "interface_hydrophobicity": interface_hydrophobicity,
        "interface_nres": interface_nres,
        "interface_interface_hbonds": interface_interface_hbonds,
        "interface_hbond_percentage": interface_hbond_percentage,
        "interface_delta_unsat_hbonds": interface_delta_unsat_hbonds,
        "interface_delta_unsat_hbonds_percentage": interface_bunsch_percentage,
    }

    # round to two decimal places
    interface_scores = {
        k: round(v, 2) if isinstance(v, float) else v
        for k, v in interface_scores.items()
    }

    return interface_scores, interface_AA, interface_residues_pdb_ids_str


def _superimpose_poses(reference_pose, align_pose, reference_chain_id, align_chain_id):
    # Take the first token if "A,B" is passed
    reference_chain_id = reference_chain_id.split(",")[0].strip()
    align_chain_id     = align_chain_id.split(",")[0].strip()

    # Chain numbers in these poses
    reference_chain = pr.rosetta.core.pose.get_chain_id_from_chain(reference_chain_id, reference_pose)
    align_chain     = pr.rosetta.core.pose.get_chain_id_from_chain(align_chain_id, align_pose)

    # Chain ranges
    ref_conf = reference_pose.conformation()
    mob_conf = align_pose.conformation()
    ref_begin = ref_conf.chain_begin(reference_chain)
    ref_end   = ref_conf.chain_end(reference_chain)
    mob_begin = mob_conf.chain_begin(align_chain)
    mob_end   = mob_conf.chain_end(align_chain)

    # Equal-length contiguous segment from starts of each chain
    len_ref = ref_end - ref_begin + 1
    len_mob = mob_end - mob_begin + 1
    k = min(len_ref, len_mob)

    # Build matching CA pairs (only add when both residues are protein and have CA)
    mob_ids = pr.rosetta.utility.vector1_core_id_AtomID()
    ref_ids = pr.rosetta.utility.vector1_core_id_AtomID()
    for off in range(k):
        r = ref_begin + off
        m = mob_begin + off
        rsd_r = reference_pose.residue(r)
        rsd_m = align_pose.residue(m)
        if rsd_r.is_protein() and rsd_r.has("CA") and rsd_m.is_protein() and rsd_m.has("CA"):
            ref_ids.append(pr.rosetta.core.id.AtomID(rsd_r.atom_index("CA"), r))
            mob_ids.append(pr.rosetta.core.id.AtomID(rsd_m.atom_index("CA"), m))

    # Need at least 3 pairs; use len(...) for vector1_* containers
    if len(mob_ids) < 3:
        raise ValueError("Not enough matched CA pairs to superimpose (need ≥3).")
    if len(mob_ids) != len(ref_ids):
        raise ValueError("Internal error: mobile/ref CA pair counts differ.")

    # ---- superimpose using the std::map overload (works on your build) ----
    atom_map = pr.rosetta.std.map_core_id_AtomID_core_id_AtomID()
    for a_m, a_r in zip(mob_ids, ref_ids):   # MOBILE -> REFERENCE
        atom_map[a_m] = a_r

    pr.rosetta.core.scoring.superimpose_pose(
        align_pose,
        reference_pose,
        atom_map
    )
    # ----------------------------------------------------------------------


def align_pdbs(reference_pdb, align_pdb, reference_chain_id, align_chain_id):
    reference_pose, align_pose = pr.pose_from_pdb(reference_pdb), pr.pose_from_pdb(align_pdb)
    _superimpose_poses(reference_pose, align_pose, reference_chain_id, align_chain_id)
    _atomic_dump_and_clean_pdb(align_pose, align_pdb)


def get_sap_score(
    pdb,
    binder_chain=None,
    only_binder=False,
    hydrophobic_aa=None,
    patch_radius=8,
    limit_sasa=1,
    avg_sasa_patch_thr=0.75,
    cdrs=None,
    pose=None,
):
    pose_ = pr.pose_from_pdb(pdb) if pose is None else pose

    selector = TrueResidueSelector()
    if binder_chain is not None and only_binder:
        pose = {
            pose_.pdb_info().chain(pose_.conformation().chain_begin(i)): p
            for i, p in zip(range(1, pose_.num_chains() + 1), pose_.split_by_chain())
        }[binder_chain]
    else:
        pose = pose_ if pose is None else pose_.clone()
        if binder_chain is not None:
            selector = ChainSelector(binder_chain)

    # Create vectors to store the results
    num_residues = pose.total_residue()

    if hydrophobic_aa is None:
        # Top from hydrophobic scale (Black S.D., Mould D.R.)
        hydrophobic_aa = ["LEU", "ILE", "PHE", "TRP", "VAL", "MET", "TYR", "ALA"]

    scale = {
        "ALA": 0.37,
        "ARG": -1.52,
        "ASN": -0.79,
        "ASP": -1.43,
        "CYS": 0.55,
        "GLN": -0.76,
        "GLU": -1.40,
        "GLY": 0.00,
        "HIS": -1.00,
        "ILE": 1.34,
        "LEU": 1.34,
        "LYS": -0.67,
        "MET": 0.73,
        "PHE": 1.52,
        "PRO": 0.64,
        "SER": -0.43,
        "THR": -0.15,
        "TRP": 1.16,
        "TYR": 1.16,
        "VAL": 1.00,
    }

    sap_score = calculate_per_res_sap(
        pose=pose, score_sel=selector, sap_calculate_sel=selector, sasa_sel=selector
    )

    def avg_sap_hydrophobic_patch(sap_score, residues):
        avg_sap = 0
        for r in residues:
            avg_sap += sap_score[r[0]]  # * scale[r[1]]
        avg_sap = avg_sap / len(residues)
        return avg_sap

    def patch_exists(hydrophobic_patches, nearby_res):
        if len(hydrophobic_patches) < 1:
            return False
        else:
            nrb = set(nearby_res)
            for hp in hydrophobic_patches:
                prev = set(hp[1])
                if len(nrb - prev) <= len(nrb) - 2:
                    return True
            return False

    exposed_hydrophobic_aa = []
    hydrophobic_patches = []
    for i in range(1, num_residues + 1):
        aa_type = pose.residue(i).name3()  # Get three letter code
        if binder_chain is not None and pose.pdb_info().chain(i) != binder_chain:
            continue
        if aa_type in hydrophobic_aa and (sap_score[i]) >= limit_sasa:
            exposed_hydrophobic_aa.append((i, aa_type))
            nearby_res = get_nearby_residues(pose, i, distance=patch_radius)
            avg_sap_patch = avg_sap_hydrophobic_patch(sap_score, nearby_res)

            if avg_sap_patch >= avg_sasa_patch_thr:
                if not patch_exists(hydrophobic_patches, nearby_res):
                    hydrophobic_patches.append((avg_sap_patch, nearby_res))

    cdr_sap = np.array(sap_score)
    if not cdrs is None:
        cdr_sap = sum(cdr_sap[cdrs])
    else:
        cdr_sap = sum(cdr_sap)

    return sum(sap_score), cdr_sap, exposed_hydrophobic_aa, hydrophobic_patches


def get_nearby_residues(pose, target_residue_number, distance=8.0):
    """
    Get all residues within a specified distance of a target residue

    Args:
        pose: PyRosetta Pose object
        target_residue_number: int, the residue number you're interested in
        distance: float, the cutoff distance in Angstroms (default 8.0Å)

    Returns:
        list of residue numbers that are within the specified distance
    """
    # Create selector for the target residue
    target_selector = ResidueIndexSelector(target_residue_number)

    # Create neighborhood selector
    neighbor_selector = NeighborhoodResidueSelector()
    neighbor_selector.set_focus_selector(target_selector)
    neighbor_selector.set_distance(distance)

    selected = neighbor_selector.apply(pose)
    nearby_residues = []
    for i in range(1, pose.total_residue() + 1):
        if selected[i]:
            nearby_residues.append((i, pose.residue(i).name3()))

    return nearby_residues


def _binder_rmsd_from_poses(reference_pose, align_pose, reference_chain_id, align_chain_id):
    # Define chain selectors for the reference and align chains
    reference_chain_selector = ChainSelector(reference_chain_id)
    align_chain_selector = ChainSelector(align_chain_id)

    # Apply selectors to get residue subsets
    reference_chain_subset = reference_chain_selector.apply(reference_pose)
    align_chain_subset = align_chain_selector.apply(align_pose)

    if not any(align_chain_subset):
        n_chains = align_pose.num_chains()
        last_res = align_pose.conformation().chain_end(n_chains)
        fallback_chain_id = align_pose.pdb_info().chain(last_res)
        align_chain_selector = ChainSelector(fallback_chain_id)
        align_chain_subset = align_chain_selector.apply(align_pose)

    # Convert subsets to residue index vectors
    reference_residue_indices = get_residues_from_subset(reference_chain_subset)
    align_residue_indices = get_residues_from_subset(align_chain_subset)

    # Create empty subposes
    reference_chain_pose = pr.Pose()
    align_chain_pose = pr.Pose()

    # Fill subposes
    pose_from_pose(reference_chain_pose, reference_pose, reference_residue_indices)
    pose_from_pose(align_chain_pose, align_pose, align_residue_indices)

    # Calculate RMSD using the RMSDMetric
    rmsd_metric = RMSDMetric()
    rmsd_metric.set_comparison_pose(reference_chain_pose)
    rmsd = rmsd_metric.calculate(align_chain_pose)

    return round(rmsd, 2)


def unaligned_rmsd(reference_pdb, align_pdb, reference_chain_id, align_chain_id):
    return _binder_rmsd_from_poses(pr.pose_from_pdb(reference_pdb), pr.pose_from_pdb(align_pdb), reference_chain_id, align_chain_id)


def aligned_binder_rmsd(reference_pdb, mobile_pdb, target_chain_id, binder_chain_id, *, reference_pose=None, mobile_pose=None):
    ref_pose = pr.pose_from_pdb(reference_pdb) if reference_pose is None else reference_pose.clone()
    mob_pose = pr.pose_from_pdb(mobile_pdb) if mobile_pose is None else mobile_pose.clone()
    _superimpose_poses(ref_pose, mob_pose, target_chain_id, target_chain_id)
    return _binder_rmsd_from_poses(ref_pose, mob_pose, binder_chain_id, binder_chain_id)


def _atomic_dump_and_clean_pdb(pose, pdb_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(pdb_path)), exist_ok=True)
    tmp = f"{pdb_path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        pose.dump_pdb(tmp)
        clean_pdb(tmp)
        os.replace(tmp, pdb_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _relax_worker(pdb_file, relaxed_pdb_path, seed, dalphaball_path):
    """Worker function for parallel Rosetta relax. Runs in a child process
    with its own PyRosetta initialization.

    On exception, writes a full traceback to ``{relaxed_pdb_path}.err`` so the
    parent (``pr_relax_parallel``) can read and print it. Without this, child
    failures only surface as a missing output file with no diagnostics.
    """
    import traceback
    try:
        pr.init(
            f"-ignore_unrecognized_res -ignore_zero_occupancy -mute all "
            f"-holes:dalphaball {dalphaball_path} "
            f"-corrections::beta_nov16 true -relax:default_repeats 1 "
            f"-run:constant_seed -run:jran {seed}"
        )

        pose = pr.pose_from_pdb(pdb_file)
        start_pose = pose.clone()

        mmf = MoveMap()
        mmf.set_chi(True)
        mmf.set_bb(True)
        mmf.set_jump(False)

        fastrelax = FastRelax()
        scorefxn = pr.get_fa_scorefxn()
        fastrelax.set_scorefxn(scorefxn)
        fastrelax.set_movemap(mmf)
        fastrelax.max_iter(200)
        fastrelax.min_type("lbfgs_armijo_nonmonotone")
        fastrelax.constrain_relax_to_start_coords(True)
        fastrelax.apply(pose)

        align = AlignChainMover()
        align.source_chain(0)
        align.target_chain(0)
        align.pose(start_pose)
        align.apply(pose)

        for resid in range(1, pose.total_residue() + 1):
            if pose.residue(resid).is_protein():
                bfactor = start_pose.pdb_info().bfactor(resid, 1)
                for atom_id in range(1, pose.residue(resid).natoms() + 1):
                    pose.pdb_info().bfactor(resid, atom_id, bfactor)

        _atomic_dump_and_clean_pdb(pose, relaxed_pdb_path)
    except Exception:
        err_path = f"{relaxed_pdb_path}.err"
        try:
            with open(err_path, "w") as fh:
                fh.write(
                    f"_relax_worker failed for pdb_file={pdb_file} seed={seed}\n\n"
                )
                fh.write(traceback.format_exc())
        except Exception:
            pass
        raise


def pr_relax_parallel(pdb_file, output_dir, design_name, dalphaball_path, n_relax=5):
    """Run parallel Rosetta FastRelax with different random seeds.

    Spawns n_relax child processes, each with its own PyRosetta initialization
    and a unique random seed. Note: each spawn re-initializes PyRosetta (~30-60s
    overhead per process), so n_relax should be kept small (3-5).

    Returns:
        list[str]: Paths to relaxed PDB files (only those that succeeded).
    """
    ctx = multiprocessing.get_context("spawn")
    relaxed_paths = []
    processes = []
    seeds = np.random.randint(0, 999999, size=n_relax).tolist()

    for i, seed in enumerate(seeds):
        relaxed_pdb_path = os.path.join(output_dir, f"{design_name}_relaxed_{i}.pdb")
        relaxed_paths.append(relaxed_pdb_path)

        if os.path.exists(relaxed_pdb_path):
            continue

        p = ctx.Process(
            target=_relax_worker,
            args=(pdb_file, relaxed_pdb_path, seed, dalphaball_path),
        )
        processes.append(p)

    for p in processes:
        p.start()
    for p in processes:
        p.join()

    missing = [p for p in relaxed_paths if not os.path.exists(p)]
    if missing:
        print(
            f"\n{'=' * 78}\n"
            f"[RELAX ERROR] {len(missing)}/{len(relaxed_paths)} parallel relax runs FAILED\n"
            f"{'=' * 78}",
            flush=True,
        )
        for p in missing:
            err_path = f"{p}.err"
            print(f"\n--- FAILED: {p} ---", flush=True)
            if os.path.exists(err_path):
                try:
                    with open(err_path) as fh:
                        print(fh.read(), flush=True)
                except Exception as exc:
                    print(f"(could not read {err_path}: {exc})", flush=True)
                # Clean up: traceback already in this log; no need to keep
                # the .err file across runs (they accumulate otherwise).
                try:
                    os.remove(err_path)
                except OSError:
                    pass
            else:
                print(
                    f"(no traceback file at {err_path} — child likely died "
                    f"before reaching the except block)",
                    flush=True,
                )
        print(f"{'=' * 78}\n", flush=True)
        relaxed_paths = [p for p in relaxed_paths if os.path.exists(p)]

    return relaxed_paths


def score_interface_ensemble(
    relaxed_pdb_paths, binder_chain="B", target_chain="A", score_mode="average"
):
    """Score interface metrics across an ensemble of relaxed structures.

    Selects best structure by lowest binder_score (most negative Rosetta energy).

    Args:
        score_mode: "average" — average numeric metrics across all runs;
                    "best" — return metrics from the single best structure only.

    Returns:
        tuple: (interface_scores, best_interface_AA, best_interface_residues, best_relaxed_pdb_path)
    """
    all_scores, all_aa, all_residues, valid_paths = [], [], [], []

    for pdb_path in relaxed_pdb_paths:
        try:
            scores, aa, residues = score_interface(pdb_path, binder_chain, target_chain)
            all_scores.append(scores)
            all_aa.append(aa)
            all_residues.append(residues)
            valid_paths.append(pdb_path)
        except Exception as e:
            print(f"Warning: score_interface failed for {pdb_path}: {e}")

    if not all_scores:
        raise RuntimeError("All score_interface calls failed in ensemble scoring")

    best_idx = int(np.argmin([s["binder_score"] for s in all_scores]))
    best_interface_AA = all_aa[best_idx]
    best_interface_residues = all_residues[best_idx]
    best_relaxed_pdb_path = valid_paths[best_idx]

    if score_mode == "best":
        return all_scores[best_idx], best_interface_AA, best_interface_residues, best_relaxed_pdb_path

    result_scores = {}
    for key in all_scores[0]:
        values = [s[key] for s in all_scores if s.get(key) is not None]
        if values and isinstance(values[0], (int, float)) and not isinstance(values[0], bool):
            result_scores[key] = np.mean(values)
        else:
            result_scores[key] = all_scores[0][key]

    return result_scores, best_interface_AA, best_interface_residues, best_relaxed_pdb_path


# Relax designed structure
def pr_relax(pdb_file, relaxed_pdb_path, *, return_pose=False):
    if not os.path.exists(relaxed_pdb_path):
        # Generate pose
        pose = pr.pose_from_pdb(pdb_file)
        start_pose = pose.clone()

        ### Generate movemaps
        mmf = MoveMap()
        mmf.set_chi(True)  # enable sidechain movement
        mmf.set_bb(
            True
        )  # enable backbone movement, can be disabled to increase speed by 30% but makes metrics look worse on average
        mmf.set_jump(False)  # disable whole chain movement

        # Run FastRelax
        fastrelax = FastRelax()
        scorefxn = pr.get_fa_scorefxn()
        fastrelax.set_scorefxn(scorefxn)
        fastrelax.set_movemap(mmf)  # set MoveMap
        fastrelax.max_iter(200)  # default iterations is 2500
        fastrelax.min_type("lbfgs_armijo_nonmonotone")
        fastrelax.constrain_relax_to_start_coords(True)
        fastrelax.apply(pose)

        # Align relaxed structure to original trajectory
        align = AlignChainMover()
        align.source_chain(0)
        align.target_chain(0)
        align.pose(start_pose)
        align.apply(pose)

        # Copy B factors from start_pose to pose
        for resid in range(1, pose.total_residue() + 1):
            if pose.residue(resid).is_protein():
                # Get the B factor of the first heavy atom in the residue
                bfactor = start_pose.pdb_info().bfactor(resid, 1)
                for atom_id in range(1, pose.residue(resid).natoms() + 1):
                    pose.pdb_info().bfactor(resid, atom_id, bfactor)

        _atomic_dump_and_clean_pdb(pose, relaxed_pdb_path)
    # Reload one clean Pose from disk: PyRosetta 2026 can corrupt C++ heap in split_by_chain() on a post-FastRelax Pose.
    return pr.pose_from_pdb(relaxed_pdb_path) if return_pose else None


def get_chain_length(pose, chain_id="A"):
    """
    Get the number of residues in a specific chain

    Parameters:
    - pose: PyRosetta pose
    - chain_id: Chain identifier (default 'A')

    Returns:
    - Number of residues in the chain
    """
    chain_length = 0
    for i in range(1, pose.total_residue() + 1):
        if pose.pdb_info().chain(i) == chain_id:
            chain_length += 1
    return chain_length


def get_cb_coordinates(residue):
    """Get CB coordinates (CA for GLY)"""
    if residue.name3() == "GLY":
        return np.array(residue.xyz("CA"))
    return np.array(residue.xyz("CB"))


def get_key_atoms(residue_name):
    """
    Get key atoms to check for each residue type
    Returns list of important atoms for VDW contacts
    """
    # Backbone atoms for all residues
    backbone = ["CA"]  # Only using CA and CB from backbone for efficiency

    # Side chain atoms by residue type
    side_chain = {
        # Hydrophobic residues
        "VAL": ["CG1", "CG2"],
        "ILE": ["CG1", "CG2", "CD1"],
        "LEU": ["CG", "CD1", "CD2"],
        "MET": ["CG", "SD", "CE"],
        "ALA": [],  # CB already in backbone
        "PRO": ["CG", "CD"],
        # Aromatic residues
        "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
        "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
        "TRP": ["CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
        # Charged residues
        "ASP": ["CG", "OD1", "OD2"],
        "GLU": ["CG", "CD", "OE1", "OE2"],
        "LYS": ["CG", "CD", "CE", "NZ"],
        "ARG": ["CG", "CD", "NE", "CZ", "NH1", "NH2"],
        "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
        # Polar residues
        "SER": ["OG"],
        "THR": ["OG1", "CG2"],
        "ASN": ["CG", "OD1", "ND2"],
        "GLN": ["CG", "CD", "OE1", "NE2"],
        # Special cases
        "GLY": [],  # No side chain
        "CYS": ["SG"],
    }

    return (
        backbone
        + side_chain.get(residue_name, [])
        + (["CB"] if residue_name != "GLY" else [])
    )


def get_residue_contacts(pdb_path, chain1="A", chain2="B", cutoff_distance=4.0, *, pose=None):
    """
    Identify all residue pairs that are in contact across the interface

    Parameters:
    - pose: PyRosetta pose
    - chain1, chain2: Chain identifiers
    - cutoff_distance: Distance cutoff for contacts (Angstroms)

    Returns:
    - Dictionary of contact information
    """
    contacts = defaultdict(list)

    # Clone caller Pose before pose.get_hbonds() to avoid PyRosetta 2026 C++ double-free on later split_by_chain().
    pose = pose_from_pdb(pdb_path) if pose is None else pose.clone()
    target_len = pose.total_residue() - get_chain_length(pose, chain2)

    # Get residues from each chain
    chain1_residues = []
    chain2_residues = []

    # Pre-calculate CB coordinates for quick distance screening
    cb_coords = {}

    for i in range(1, pose.total_residue() + 1):
        chain = pose.pdb_info().chain(i)
        if chain == chain1:
            chain1_residues.append(i)
            cb_coords[i] = get_cb_coordinates(pose.residue(i))
        elif chain == chain2:
            chain2_residues.append(i)
            cb_coords[i] = get_cb_coordinates(pose.residue(i))

    chain1_offset = min(chain1_residues) - 1
    # Create HBond set for hydrogen bond detection
    hbond_set = pose.get_hbonds()

    # Pre-calculate all hydrogen bonds
    hbonds = defaultdict(list)
    for hbond in hbond_set.hbonds():
        don_res = hbond.don_res()
        acc_res = hbond.acc_res()
        if pose.pdb_info().chain(don_res) != pose.pdb_info().chain(acc_res):
            hbonds[(don_res, acc_res)].append(hbond)

    # Extended cutoff for initial screening (to catch all possible interactions)
    extended_cutoff = max(cutoff_distance, 5.0) + 4.0  # Add buffer for side chains

    # Analyze each residue pair, but only if CB atoms are within extended cutoff
    for res1 in chain1_residues:
        res1_obj = pose.residue(res1)
        res1_name = res1_obj.name3()

        for res2 in chain2_residues:
            # Quick CB distance check first
            if np.linalg.norm(cb_coords[res1] - cb_coords[res2]) > extended_cutoff:
                continue

            res2_obj = pose.residue(res2)
            res2_name = res2_obj.name3()

            # Initialize contact info
            contact_types = set()
            min_distance = float("inf")

            # Check representative atoms for contact instead of all atoms
            # For each residue, we'll check backbone and one or two side chain atoms
            # Get key atoms for both residues
            atoms_to_check1 = get_key_atoms(res1_name)
            atoms_to_check2 = get_key_atoms(res2_name)

            # Check distances between representative atoms
            for atom1 in atoms_to_check1:
                for atom2 in atoms_to_check2:
                    try:
                        distance = np.linalg.norm(
                            np.array(res1_obj.xyz(atom1))
                            - np.array(res2_obj.xyz(atom2))
                        )
                        if distance <= cutoff_distance:
                            min_distance = min(min_distance, distance)
                            contact_types.add("VDW Contact")
                    except KeyError:
                        continue

            # Check for hydrogen bonds (using pre-calculated hbonds)
            if (res1, res2) in hbonds or (res2, res1) in hbonds:
                contact_types.add("H-bond")
                for hbond in hbonds.get((res1, res2), []) + hbonds.get(
                    (res2, res1), []
                ):
                    don_res = pose.residue(hbond.don_res())
                    acc_res = pose.residue(hbond.acc_res())
                    don_coords = np.array(don_res.xyz(hbond.don_hatm()))
                    acc_coords = np.array(acc_res.xyz(hbond.acc_atm()))
                    hbond_distance = np.linalg.norm(don_coords - acc_coords)
                    min_distance = min(min_distance, hbond_distance)

            # Check for potential salt bridge
            if min_distance <= 4.0:  # Typical salt bridge distance
                if (
                    res1_name in ["ARG", "LYS", "HIS"] and res2_name in ["ASP", "GLU"]
                ) or (
                    res2_name in ["ARG", "LYS", "HIS"] and res1_name in ["ASP", "GLU"]
                ):
                    contact_types.add("Salt-bridge")

            # Check for potential hydrophobic interaction
            hydrophobic = [
                "ALA",
                "VAL",
                "LEU",
                "ILE",
                "MET",
                "PHE",
                "TRP",
                "PRO",
                "TYR",
            ]
            if min_distance <= 5.0:  # Typical hydrophobic interaction distance
                if res1_name in hydrophobic and res2_name in hydrophobic:
                    contact_types.add("Hydrophobic")

            # If any contacts were found, store the information
            if contact_types:
                key = (res1 - chain1_offset, res2 - target_len)
                contacts[key] = {
                    "distance": min_distance,
                    "types": sorted(list(contact_types)),
                }

    return contacts


def find_nearby_residues_from_pdb(
    pdb_path: str,
    target_residues: list[int],
    distance_threshold: float = 6.0,
    chain: str = "A",
    *,
    pose=None,
) -> list[int]:
    """
    Find residues near target residue(s) within a specified distance threshold
    for a specific chain.

    Parameters:
    -----------
    pdb_path : str
        Path to the PDB file to be loaded
    target_residues : int or List[int]
        Sequence position(s) within the specified chain (1-indexed for that chain)
    distance_threshold : float, optional
        Maximum distance (in Angstroms) to consider a residue as "nearby"
        Default is 3.0 Angstroms
    chain : str, optional
        Chain identifier to analyze. Default is 'A'

    Returns:
    --------
    List of tuples containing:
    - Original target residue number (in chain)
    - Nearby residue sequence position (in chain)
    - Distance from the target residue
    """

    if pose is None:
        try:
            pose = pose_from_pdb(pdb_path)
        except Exception as e:
            raise ValueError(f"Error loading PDB file {pdb_path}: {e}")

    # Normalize input to a list
    if isinstance(target_residues, int):
        target_residues = [target_residues]

    # Get chain mapping
    chain_residues = {}
    current_chain = ""
    current_chain_start = 1

    for i in range(1, pose.total_residue() + 1):
        res_chain = pose.pdb_info().chain(i)

        if res_chain != current_chain:
            if current_chain:
                chain_residues[current_chain] = (current_chain_start, i - 1)
            current_chain = res_chain
            current_chain_start = i

    # Add the last chain
    chain_residues[current_chain] = (current_chain_start, pose.total_residue())

    # Validate chain exists
    if chain not in chain_residues:
        raise ValueError(
            f"Chain {chain} not found in the PDB file. Available chains: {list(chain_residues.keys())}"
        )

    # Get start and end residues for the specified chain
    chain_start, chain_end = chain_residues[chain]

    # Validate input residue numbers for the specific chain
    for res in target_residues:
        if res < 1 or res > (chain_end - chain_start + 1):
            raise ValueError(
                f"Invalid residue number {res} for chain {chain}. Chain has {chain_end - chain_start + 1} residues."
            )

    # List to store nearby residues
    nearby_residues = []

    # Iterate through each target residue
    for target_relative in target_residues:
        # Convert relative chain position to absolute pose position
        target_residue = chain_start + target_relative - 1

        # Get the 3D coordinates of the target residue's CA atom
        target_coords = pose.residue(target_residue).atom("CA").xyz()
        name_target = pose.residue(target_residue).name3()

        # Iterate through residues in the specified chain
        for res_num in range(chain_start, chain_end + 1):
            # Skip the target residue itself
            if res_num == target_residue:
                nearby_residues.append(res_num - chain_start + 1)
                continue

            # Get CA atom coordinates for the current residue
            current_coords = pose.residue(res_num).atom("CA").xyz()
            name_current = pose.residue(res_num).name3()

            # Calculate Euclidean distance
            distance = np.linalg.norm(current_coords - target_coords)

            # Check if within distance threshold
            if distance <= distance_threshold:
                # Convert absolute residue number back to chain-relative
                nearby_residues.append(res_num - chain_start + 1)

    return np.array(nearby_residues)


def relax_and_score_bundle(job: dict) -> dict:
    """Shared relax + interface/hotspot/SAP/RMSD scoring on one clean reloaded Pose."""
    ext_pdb, b_chain, t_chain = job["external_pdb"], job.get("binder_chain", "B"), job.get("target_chain", "A")
    loop_sc, multi = bool(job.get("compute_loop_sc", False)), bool(job.get("multi_relax", False))
    if multi:
        out_dir = job.get("output_dir") or os.path.dirname(os.path.abspath(job["relaxed_pdb_path"]))
        seeds = [int(s) for s in (job.get("seeds") or np.random.randint(0, 999999, size=int(job.get("n_relax", 5))))]
        tasks = [(os.path.join(out_dir, f"{job['design_name']}_relaxed_{i}.pdb"), s) for i, s in enumerate(seeds)]
    else:
        tasks = [(job["relaxed_pdb_path"], job.get("seed"))]

    scores_list, relaxed_paths, best = [], [], None
    for path_i, seed_i in tasks:
        try:
            if seed_i is not None:
                pr.rosetta.numeric.random.rg().set_seed("mt19937", int(seed_i))
            pose_i = pr_relax(ext_pdb, path_i, return_pose=True)
            sc_i, aa_i, res_i = score_interface(path_i, b_chain, target_chain=t_chain, pose=pose_i, compute_loop_sc=loop_sc)
            sc_i = {str(k): (v.item() if hasattr(v, "item") else v) for k, v in sc_i.items()}
            scores_list.append(sc_i)
            relaxed_paths.append(path_i)
            if best is None or float(sc_i["binder_score"]) < best[0]:
                best = (float(sc_i["binder_score"]), path_i, pose_i, sc_i, aa_i, res_i)
        except Exception as e:
            if not multi:
                raise
            print(f"Warning: multi_relax failed for {path_i}: {e}")
    if best is None:
        raise RuntimeError("All multi_relax + score_interface runs failed")
    _, relaxed_pdb, pose, best_sc, aa, res = best
    iface_scores = best_sc if (not multi or job.get("relax_score_mode", "average") == "best") else {
        k: (float(np.mean(vs)) if (vs := [s[k] for s in scores_list if s.get(k) is not None]) and isinstance(vs[0], (int, float)) and not isinstance(vs[0], bool) else scores_list[0][k])
        for k in scores_list[0]
    }
    hotspot_data = {}
    for ch, ch_hotspots in (job.get("target_hotspots_by_chain") or {}).items():
        nearby = [int(r) for r in find_nearby_residues_from_pdb(relaxed_pdb, ch_hotspots, distance_threshold=float(job.get("hotspot_distance_threshold", 5.3)), chain=ch, pose=pose)] if ch_hotspots else []
        contacts = get_residue_contacts(relaxed_pdb, ch, b_chain, float(job.get("residue_contact_distance", 6.0)), pose=pose)
        hotspot_data[ch] = {"hotspot_region": nearby, "contacts": {(int(k[0]), int(k[1])): {"distance": float(v["distance"]), "types": list(v["types"])} for k, v in contacts.items()}}
    sap_score, cdr_sap, _, patches = get_sap_score(
        relaxed_pdb, binder_chain=b_chain, only_binder=True, limit_sasa=job.get("sap_limit_sasa", 1),
        patch_radius=job.get("sap_patch_radius", 8), avg_sasa_patch_thr=job.get("sap_avg_sasa_patch_thr", 0.75),
        cdrs=job.get("cdr_positions"), pose=pose,
    )
    binder_rmsd = 100.0
    if job.get("trajectory_pdb_af"):
        try:
            binder_rmsd = float(aligned_binder_rmsd(ext_pdb, job["trajectory_pdb_af"], t_chain, b_chain))
        except Exception:
            binder_rmsd = 100.0
    return {
        "relaxed_pdb_path": relaxed_pdb, "relaxed_paths": relaxed_paths, "interface_scores": iface_scores,
        "interface_AA": {str(k): int(v) for k, v in aa.items()}, "interface_residues": str(res),
        "hotspot_data": hotspot_data, "sap_score": float(sap_score), "cdr_sap": float(cdr_sap),
        "hydrophobic_patches_binder": [(float(s), [(int(i), str(a)) for i, a in p]) for s, p in patches],
        "binder_rmsd": binder_rmsd,
    }
