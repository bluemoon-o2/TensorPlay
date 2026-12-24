# Self-hosted runner kit

Reusable setup notes for TensorPlay's custom CI runners.

## Runner profiles

`_binary-build-test.yml` derives compile parallelism from the runner name so a
shared workflow works on hosted runners and larger self-hosted pods:

| Runner name contains | Hardware | `MAX_JOBS` | `FLASH_ATTENTION_MAX_JOBS` | `TP_CUDA_COMPILE_JOBS` |
|---|---|---:|---:|---:|
| `tensorplay-runner-48c` | 48 cores / 96 GB pod (oom.group=1) | 8 | 8 | 6 |
| `tensorplay-runner` | 20 cores / 30 GB pool | 4 | 3 | auto (bounded by `MAX_JOBS`) |
| default / hosted | 4 cores / 16 GB | 2 (CUDA) | 2 | auto (bounded by `MAX_JOBS`) |

Each nvcc invocation compiles two architectures in parallel (`--threads 2`),
and one fat-architecture `cicc` process peaks around 3.5 GiB.  The earlier
21-job/15-FlashAttention profile reached 24 concurrent `cicc` processes,
86 GB anon / 92 GB cgroup current, and because the pod cgroup has
`memory.oom.group=1` the kernel killed the whole container at the 96 GiB
limit (restart wiped the ephemeral rootfs).  The 8-job profile caps this at
16 `cicc` processes (~60 GB peak) and keeps the container alive.

## Setting up a 48c/90GB pod

The pod needs Linux x64, `curl`, `tar`, and Python 3 (plus CUDA toolkits
provided by the build workflow). It does **not** need a GPU.

Generate a repo-admin PAT and run:

```bash
export GITHUB_TOKEN=ghp_...   # or pass --token <registration-token>
bash tools/ops/runner-kit/setup-pod-runner.sh \
  --name tensorplay-runner-48c-1 \
  --labels tensorplay-runner-48c \
  --ephemeral
```

`--ephemeral` runs exactly one job and self-deregisters; this is the recommended
mode for rented pods started per publish/nightly run. Omit it for a persistent
custom-CI pod (the runner stays online for queued jobs). The script runs the
listener in the foreground, so use a systemd unit, container entrypoint, or
`tmux`/`nohup` to keep it alive.

The script only prints the runner name/labels, never the token. It also avoids
storing the runner token in the runner directory.

## Routing jobs to the runner

`publish.yml` accepts a `linux_cuda_runner` dispatch input. Route Linux CUDA
lanes to the pod with:

```text
lanes = linux-x86_64-cu130
linux_cuda_runner = tensorplay-runner-48c
```

One pod runs one job at a time; the 90 GB memory budget cannot host two
concurrent wheel builds. Three Python lanes consequently run sequentially on a
single pod (~1–1.5 h each), or use one ephemeral pod per lane if wall time is
more important than pod count.

## Safety and cost

- Route only trusted events (`main`, release tags, nightly, manual publish) to
  self-hosted runners. Never route fork `pull_request` workflows to them.
- Prefer `--ephemeral` so a job cannot inherit state from a previous checkout.
- Stop the pod when no job is queued; a 48c/90GB pod at 0.96 CNY/h costs about
  1 CNY per full build, while keeping it online 24x7 costs about 690 CNY/month.

### Restoring a restarted container

Rented pods keep `/data` on a persistent volume but recreate the container
rootfs on restart.  That drops `/etc/pip.conf`, `/root/.gitconfig`,
`/opt/hostedtoolcache` and `/usr/local/bin/sccache`.  Run the env bootstrap
first on every fresh container start (and after the runner has been configured
once):

```bash
bash tools/ops/runner-kit/setup-pod-env.sh \
  --state-dir /data --runner-dir /data/runner --mirror-dir /data/mirrors \
  --start-runner
```

It restores the persistent pieces from `/data`:

- the PyPI mirror in `/etc/pip.conf` (needed for the exact NVIDIA cu13 pins);
- `safe.directory=*` and the `insteadOf` rules for the local git mirrors;
- `/opt/hostedtoolcache` and the pip-cache symlinks into the runner tool cache;
- the static `sccache` binary staged at `/data/bin/sccache`;
- the stable `runner/start-runner.sh` entrypoint with the pod environment.

The script is idempotent and safe to run while the runner is idle.  The mirror
refresh in the build workflow bypasses the global `insteadOf` rewrite, so new
commits pushed to `main` are fetched from GitHub instead of looping back to the
local mirror.

`install.sh` remains the site-specific bootstrap for the 20c/30GB runner host
(proxy/mirror/S3 cache kit). The pod script above is the portable path for
rented Linux VMs/containers.
