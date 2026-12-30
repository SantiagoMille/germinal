"""
Run Germinal for Antibody design.
"""

from collections import deque
from contextlib import nullcontext
import csv
import os
import time
from omegaconf import DictConfig
import hydra
import numpy as np

from germinal.filters.pyrosetta_pool import PyRosettaWorkerPool
from germinal.utils import afm, utils, config
from germinal.utils.io import Trajectory


def _count_csv_rows(path) -> int:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, "r", newline="") as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    afm.configure_afm_pre_jax(cfg)
    import pyrosetta as pr
    # process hydra configuration
    processed_cfg = config.process_config(cfg)
    # get the individual settings
    prelim_run_settings, target_settings, initial_filters, final_filters = (
        processed_cfg.values()
    )
    # initialize run. adds design_path to run_settings
    io, run_settings = config.initialize_germinal_run(
        prelim_run_settings, target_settings
    )

    io.save_run_config(run_settings, target_settings)
    # initialize pyrosetta
    pr.init(
        f"-ignore_unrecognized_res -ignore_zero_occupancy -mute all "
        f"-holes:dalphaball {run_settings['dalphaball_path']} "
        f"-corrections::beta_nov16 true -relax:default_repeats 1"
    )
    print(f"============================\nExperiment name: {run_settings['experiment_name']}\n============================")
    print(f"Processed config: {target_settings}\n{initial_filters}\n{final_filters}")

    pool_cm = (
        PyRosettaWorkerPool(run_settings["dalphaball_path"], max_workers=max(1, int(run_settings.get("pyrosetta_pool_workers", 2))))
        if run_settings.get("async_pyrosetta_final", True) else nullcontext(None)
    )
    with pool_cm as pyrosetta_pool:
        _run_campaign(io, run_settings, target_settings, initial_filters, final_filters, pyrosetta_pool=pyrosetta_pool)


def _run_campaign(io, run_settings, target_settings, initial_filters, final_filters, pyrosetta_pool=None):
    from colabdesign.af.prep import offload_ablm_to_cpu
    from germinal.design.design import germinal_design
    from germinal.filters import filter_utils, protenix, redesign

    # Initialize pre-set seeds for experiments if desired
    if run_settings["pregenerate_seeds"]:
        # Pre-generate seeds for reproducibility
        np.random.seed(1)
        run_seeds = [
            np.random.randint(2**32 - 1)
            for _ in range(run_settings["max_trajectories"])
        ]
    else:
        # Use a random initial seed for this run
        init_seed = int(time.time_ns()) % (2**32 - 1)
        print(f"Initial seed: {init_seed}")
        np.random.seed(init_seed)
    
    start_time, failed_design, num_accepted, num_failed, attempted = time.time(), 0, 0, 0, 0
    saved_accepted = _count_csv_rows(io.layout.accepted / "designs.csv")
    saved_all = _count_csv_rows(io.layout.all_csv)
    max_passing, max_hallucinated = run_settings["max_passing_designs"], run_settings["max_hallucinated_trajectories"]
    pending, max_in_flight = deque(), max(2, int(run_settings.get("pyrosetta_pool_workers", 2)) * 2)

    def _cap_reason():
        if saved_accepted >= max_passing:
            return "Max accepted trajectories reached. Exiting Loop."
        if saved_all >= max_hallucinated:
            return "Max hallucinated trajectories reached. Exiting Loop."
        return None

    def _commit_candidate(mpnn_traj, abmpnn_seq, traj_t0, fm, fr, accepted, final_struct):
        nonlocal num_accepted, num_failed, saved_accepted, saved_all
        if _cap_reason() is not None:
            return
        mpnn_traj.update_filtering_metrics({**fm, **fr})
        mpnn_traj.set_final_struct(final_struct)
        mpnn_traj.update_other_metrics({
            "trajectory_sequence": abmpnn_seq["seq"], "design_time": utils.get_clean_time(time.time(), traj_t0),
            "abmpnn_score": abmpnn_seq["score"], "abmpnn_seqid": abmpnn_seq["seqid"],
        })
        mpnn_traj.set_save_location("accepted" if accepted else "redesign_candidates")
        io.save_trajectory(mpnn_traj)
        saved_all += 1
        if accepted:
            print(f"========================================\nDesign {mpnn_traj.design_name} accepted!\n========================================")
            num_accepted += 1
            saved_accepted += 1
        else:
            num_failed += 1
        utils.clear_memory(clear_jax=False)

    def _drain_pending(block: bool = False, limit: int = 0) -> None:
        while pending and (block or len(pending) > limit or pending[0][0].done()):
            if _cap_reason() is not None:
                while pending:
                    pending.popleft()[0].cancel()
                return
            fut, ctx, mpnn_traj, abmpnn_seq, traj_t0 = pending.popleft()
            bundle = fut.result()
            if _cap_reason() is None:
                fm, fr, accepted, final_struct, _ = filter_utils.finalize_filters(bundle, ctx)
                _commit_candidate(mpnn_traj, abmpnn_seq, traj_t0, fm, fr, accepted, final_struct)

    # =================================== Germinal hallucination loop
    for i in range(run_settings["max_trajectories"]):
        _drain_pending(block=False, limit=max_in_flight)
        if (reason := _cap_reason()) is not None:
            print(reason)
            break
        attempted = i + 1

        # set seed for trajectory
        trajectory_start_time = time.time()
        if run_settings["pregenerate_seeds"]:
            seed = run_seeds[i]
        else:
            seed = int(np.random.randint(0, 999999, size=1, dtype=int)[0])

        # Unique design name
        design_name = f"{target_settings['target_name']}_{run_settings['type']}_s{seed}"

        if io.check_existing_seed(seed):
            print(f"Trajectory {i} with seed {seed} already exists. Trying new seed.")
            continue

        trajectory = Trajectory(
            design_name,
            run_settings["experiment_name"],
            ",".join(map(str, run_settings["cdr_lengths"])),
            target_settings["target_hotspots"],
        )
        trajectory.set_save_location("trajectories")

        print(f"\nStarting trajectory {i + 1}: {design_name}")

        # Germinal design function
        design_output = germinal_design(
            design_name, run_settings, target_settings, io, seed
        )

        # retrieve hallucination status
        trajectory_metrics_last = utils.copy_dict(design_output.aux["log"])  # final log
        hallucination_success = trajectory_metrics_last.get("terminate", "") == ""
        # if hallucination failed, continue to next trajectory
        if not hallucination_success:
            trajectory_time = utils.get_clean_time(time.time(), trajectory_start_time)
            print(f"Trajectory took: {trajectory_time}\n")
            failed_design += 1
            num_failed += 1
            continue

        # retrieve hallucination metrics
        trajectory_metrics = utils.copy_dict(design_output._tmp["best"]["log"])
        trajectory.update_trajectory_metrics(trajectory_metrics)
        trajectory_sequence = design_output._tmp["best"]["seq"]
        target_len = design_output._target_len
        trajectory_pdb_af = str(
            io.layout.trajectories / f"structures/{design_name}.pdb"
        )
        trajectory.update_other_metrics(
            {
                "trajectory_pdb_af": trajectory_pdb_af,
                "trajectory_sequence": trajectory_sequence,
                "target_len": target_len,
            }
        )
        trajectory.set_save_location("trajectories")
        # calculate time for trajectory
        trajectory_time = utils.get_clean_time(time.time(), trajectory_start_time)
        print(f"Trajectory took: {trajectory_time}\n")

        # Offload cached AbLM to CPU before external cofolding — frees GPU VRAM without discarding weights
        offload_ablm_to_cpu()
        utils.flush_torch_cache()
        afm.release_accelerator_pools()

        # ====================================================================================
        # First filter check - cofold and check basic structural filters
        # ====================================================================================
        select_mode = run_settings.get("af3_structure_select_mode", "best")
        multi_relax = run_settings.get("multi_relax", False)

        print("Running initial cofolding filters")
        filter_metrics, filter_results, pass_initial_filters, final_struct, _ = (
            filter_utils.run_filters(
                trajectory,
                run_settings,
                target_settings,
                initial_filters,
                io,
                trajectory_sequence,
                trajectory_pdb_af,
                target_len,
                select_mode=select_mode,
                af3_seed_size=3,  # fixed for initial filters — not user-configurable
            )
        )

        utils.clear_memory(clear_jax=False)
        if not pass_initial_filters:
            # save trajectory as not passing initial cofolding filters
            print("Trajectory not passing initial cofolding filters, skipping to next trajectory")
            complete_filter_data = {**filter_metrics, **filter_results}
            trajectory.update_filtering_metrics(complete_filter_data)
            trajectory.set_final_struct(final_struct)
            trajectory.update_other_metrics(
                {
                    "design_time": utils.get_clean_time(
                        time.time(), trajectory_start_time
                    ),
                }
            )
            trajectory.set_save_location("trajectories")
            io.save_trajectory(trajectory)
            saved_all += 1
            num_failed += 1
            continue

        # ====================================================================================
        # AbMPNN redesign
        # ====================================================================================
        print("\nStarting AbMPNN redesign...\n")
        abmpnn_sequences, abmpnn_success = redesign.run_abmpnn_redesign_pipeline(
            trajectory_pdb_af=trajectory_pdb_af,
            run_settings=run_settings,
            atom_distance_cutoff=run_settings["atom_distance_cutoff"],
            target_chain=target_settings["target_chain"],
            binder_chain=target_settings["binder_chain"],
        )

        if not abmpnn_success:
            print("MPNN redesign failed, skipping to next trajectory")
            continue

        # ====================================================================================
        # Final filter check - run filters on MPNN redesigned sequences
        # ====================================================================================

        # Process MPNN redesigned sequences
        if len(abmpnn_sequences) > 0:
            batch_preds = None
            af3_seed_size = run_settings.get("num_af3_seed", 5)
            if (
                run_settings["structure_model"] == "protenix"
                and run_settings.get("batch_protenix_final", True)
                and len(abmpnn_sequences) > 1
            ):
                offload_ablm_to_cpu()
                utils.flush_torch_cache()
                afm.release_accelerator_pools()
                t_chains = target_settings["target_chain"]
                seqs_pdb = utils.get_sequence_from_pdb(run_settings["starting_pdb_complex"])
                t_seqs = [seqs_pdb[ch] for ch in t_chains.split(",")]
                jobs = [
                    {
                        "binder_seq": s["seq"], "target_seq": t_seqs, "target_chains": t_chains,
                        "binder_chain": target_settings["binder_chain"],
                        "design_name": f"{design_name}_abmpnn_{j + 1}",
                        "seeds": [int(x) for x in np.random.randint(0, 999999, size=af3_seed_size)],
                    }
                    for j, s in enumerate(abmpnn_sequences)
                ]
                try:
                    batch_preds = protenix.run_protenix_batch(
                        jobs, str(io.layout.trajectories / "structures"), run_settings,
                        msa_mode=run_settings["msa_mode"], select_mode=select_mode,
                    )
                except Exception as exc:
                    print(f"[PROTENIX WARNING] Batched cofolding failed ({exc}); falling back to serial.", flush=True)
                    batch_preds = None

            for j, abmpnn_sequence in enumerate(abmpnn_sequences):
                _drain_pending(block=False, limit=max_in_flight - 1)
                if _cap_reason() is not None:
                    break
                mpnn_trajectory = trajectory.copy()
                mpnn_trajectory.rename(f"{design_name}_abmpnn_{j + 1}")
                pred = batch_preds.get(mpnn_trajectory.design_name) if batch_preds is not None else None
                if batch_preds is not None and pred is None:
                    num_failed += 1
                    continue

                print("Running final filters on AbMPNN redesigned sequences")
                f_args = (mpnn_trajectory, run_settings, target_settings, final_filters, io, abmpnn_sequence["seq"], trajectory_pdb_af, target_len)
                f_kw = dict(multi_relax=multi_relax, select_mode=select_mode, af3_seed_size=af3_seed_size, precomputed_prediction=pred)
                if pyrosetta_pool is not None:
                    fut, ctx = filter_utils.submit_filters_async(pyrosetta_pool, *f_args, **f_kw)
                    pending.append((fut, ctx, mpnn_trajectory, abmpnn_sequence, trajectory_start_time))
                else:
                    fm, fr, accepted, final_struct, _ = filter_utils.run_filters(*f_args, **f_kw)
                    _commit_candidate(mpnn_trajectory, abmpnn_sequence, trajectory_start_time, fm, fr, accepted, final_struct)

    _drain_pending(block=True)
    # print and save final run summary
    total_runtime = utils.get_clean_time(time.time(), start_time)
    run_summary = f"Finished all designs after {attempted} attempted trajectories.\n" \
                  f"{failed_design} designs failed initial Germinal design.\n" \
                  f"{num_failed} designs failed filters and were rejected.\n" \
                  f"{num_accepted} designs passed all filters and were accepted.\n" \
                  f"Elapsed: {total_runtime}."
    print(run_summary)
    with open(str(io.layout.root / "run_summary.txt"), "w") as f:
        f.write(run_summary)


if __name__ == "__main__":
    main()
