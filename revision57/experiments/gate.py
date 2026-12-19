"""Block until the GPU and CPU are quiet (other workloads finished); print the gate record."""
import json, sys
sys.path.insert(0, r"<PROJECT_ROOT>\outputs\revision57\experiments\B2_config_benchmark")
import bench
print(json.dumps(bench.wait_for_quiet(5.0, 40.0, 30, 8 * 3600, min_commit_gib=10.0, max_vram_mib=1500.0)), flush=True)
